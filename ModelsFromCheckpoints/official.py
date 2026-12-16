"""
The OFFICIAL DeepGaze II & ICF (Kümmerer et al., ICCV 2017), ported 1:1 from the
authors' TensorFlow checkpoints (DeepGazeII.ckpt & ICF.ckpt) to PyTorch.

1. DeepGaze II Architecture (as read from DeepGazeII.ckpt.meta):
   image (RGB, 0..255, full resolution H x W)
    -> 2x2 average pooling (SAME)                         = input downsampled by 2
    -> RGB->BGR, minus [103.94, 116.78, 123.68]           (Caffe VGG preprocessing)
    -> VGG-19 (SAME convs, SAME 2x2 max pools)
    -> conv5_1, relu5_1, relu5_2, conv5_3, relu5_4
    -> each upsampled x8 by repetition (nearest), cropped (top-left) to ceil(H/4) x ceil(W/4)
    -> readout: conv1 (5 x 512 -> 16, bias) ReLU, conv2 (16->32) ReLU, conv3 (32->2) ReLU,
                conv4 (2->1, NO bias, NO ReLU)
    -> Gaussian blur: fixed 41-tap kernel, learned sigma (~5.9 grid px), replication padding
    -> + alpha * avgpool4x4(log centerbias)               (alpha ~0.74 is LEARNED; not in the paper)
    -> log-softmax at 1/4 resolution
    -> x4 nearest upsampling, crop to H x W, renormalize
   ensemble: log(mean_i exp(log_density_i)) over the 10 readout networks.

2. ICF (Intensity Contrast Features) Architecture (as read from ICF.ckpt & ICF.ckpt.meta):
   image (RGB, 0..255, full resolution H x W)
    -> 2x2 average pooling (SAME)                         = input downsampled by 2
    -> x / 256.0 - 0.5                                    (centered [-0.5, 0.5) scaling)
    -> 3-channel empirical MIT1003 PCA color projection (`features1/color_pca/Tensordot/b`):
         M_pca = [[ 0.400527, -0.815742,  0.417306],
                  [-0.727594, -0.006323,  0.685978],
                  [-0.556942, -0.578382, -0.596062]]
    -> per PCA channel (c0, c1, c2) at 1/2 resolution across sigmas = (5, 10, 20, 40, 80)
       using fixed 171-tap (r=85) replicate-padded separable Gaussian kernels:
         - 5 local intensity maps: I_s = G_s * C
         - 5 local contrast maps:  V_s = G_s * (C - I_s)^2
       concatenated as [c0_int(5), c0_con(5), c1_int(5), c1_con(5), c2_int(5), c2_con(5)] = 30 ch
    -> 4x4 max pooling (SAME)                             = 30 feature channels on the 1/8 grid
    -> readout: conv1 (30 -> 16, bias) ReLU, conv2 (16->32) ReLU, conv3 (32->2) ReLU,
                conv4 (2->1, NO bias, NO ReLU)
    -> Gaussian blur: fixed 41-tap kernel, learned sigma, replication padding
    -> + alpha * avgpool8x8(log centerbias)
    -> log-softmax at 1/8 resolution
    -> x8 nearest upsampling, crop to H x W, renormalize
   ensemble: log(mean_i exp(log_density_i)) over the 10 readout networks.

Usage:
    # CLI helper pattern:
    # python -c "from official import method_name; method_name(args)"
    
    cb = centerbias_for_image('path/to/centerbias.npy', image.shape[:2])
    log_density = model.predict(image, cb) # (H, W) numpy

    # DeepGaze II
    convert_dg2_tf_checkpoint('checkpoints/DeepGazeII/DeepGazeII.ckpt', 'checkpoints/DeepGazeII/deepgaze2_official.pt')
    dg2 = OfficialDeepGazeII.load('checkpoints/DeepGazeII/deepgaze2_official.pt').to('cuda')

    # ICF
    convert_icf_tf_checkpoint('checkpoints/ICF/ICF.ckpt', 'checkpoints/ICF/icf_official.pt')
    icf = OfficialICF.load('checkpoints/ICF/icf_official.pt').to('cuda')
"""
from pathlib import Path
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections.abc import Iterable

VGG_BLOCKS = [2, 2, 4, 4, 4]
VGG_CHANNELS = [64, 128, 256, 512, 512]
FEATURE_LAYERS = ["conv5_1", "relu5_1", "relu5_2", "conv5_3", "relu5_4"]
BGR_MEAN = (103.94000244140625, 116.77999877929688, 123.68000030517578)


# -------- Shared TensorFlow-Parity Ops & Readout Module & Model Architecture --------

def _same_pads(n: int, k: int) -> tuple[int, int]:
    """Compute asymmetric TensorFlow `SAME padding (pad_before, pad_after) for stride k."""
    out = math.ceil(n / k)
    total = max((out - 1) * k + k - n, 0)
    return total // 2, total - total // 2  # TF puts the smaller half before

def tf_avg_pool_same(x: torch.Tensor, k: int) -> torch.Tensor:
    """TF AvgPool (kernel=stride=k, padding='SAME'), excluding padded zeros from the mean."""
    pt, pb = _same_pads(x.shape[-2], k)
    pl, pr = _same_pads(x.shape[-1], k)
    ones = torch.ones_like(x[:, :1])
    s = F.avg_pool2d(F.pad(x, (pl, pr, pt, pb)), k, k)
    c = F.avg_pool2d(F.pad(ones, (pl, pr, pt, pb)), k, k)
    return s / c

def tf_conv2d_same(x: torch.Tensor, weight: torch.Tensor, stride: int = 1) -> torch.Tensor:
    """2D convolution with exact TensorFlow SAME asymmetric padding."""
    kH, kW = weight.shape[-2:]
    out_h = math.ceil(x.shape[-2] / stride)
    out_w = math.ceil(x.shape[-1] / stride)
    pad_h = max((out_h - 1) * stride + kH - x.shape[-2], 0)
    pad_w = max((out_w - 1) * stride + kW - x.shape[-1], 0)
    pt, pb = pad_h // 2, pad_h - pad_h // 2
    pl, pr = pad_w // 2, pad_w - pad_w // 2
    if pt or pb or pl or pr:
        x = F.pad(x, (pl, pr, pt, pb))
    return F.conv2d(x, weight, stride=stride)

class OfficialReadout(nn.Module):
    """4-layer 1x1 convolutional readout head + learned Gaussian blur (sigma) and center-bias weight (alpha)."""

    def __init__(self, in_channels: int = 2560):
        super().__init__()
        # Conv2d and Parameter are classes. Both are registered as parameters, so load_state_dict() in OfficialModel.load() can overwrites these later.
        # Each Conv2d is a convolutional layer, initiated with random weights and bias.
        # Default: stride = 1, padding = 0. 1x1 conv, so it's pixel-wise, spatial dimension is preserved, no padding needed.
        # Conv2d(in_channels, out_channels, kernel_size), and bias shape [out_channels] if bias=True.
        self.conv1 = nn.Conv2d(in_channels, 16, 1)
        self.conv2 = nn.Conv2d(16, 32, 1)
        self.conv3 = nn.Conv2d(32, 2, 1)
        self.conv4 = nn.Conv2d(2, 1, 1, bias=False) # Last layer has no Bias.
        # nn.Parameter register the scalars as parameters.
        # torch.tenser constructs a scalar torch.Tensor, float32 by default. 1.0 and 5.0 are default values, overwritten later.
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.sigma = nn.Parameter(torch.tensor(5.0))

    def saliency(self, upsampled_features: torch.Tensor) -> torch.Tensor:
        """Compute a blurred pre-centerbias log-saliency map from backbone features.

        Passes upsampled_features through four sequential 1x1 convolutional layers
        (with ReLU activations on the first three layers and no activation on the final projection),
        then smooths the resulting single-channel logit map using a
        separable 41-tap 2D Gaussian blur parameterized by self.sigma.

        Args:
            upsampled_features: Upsampled backbone feature tensor of shape
                (B, C_in, H, W), where C_in is 2560 for DeepGaze II or 30 for ICF.
        Returns:
            Unnormalized, Gaussian-smoothed pre-centerbias log-saliency tensor of shape
            (B, 1, H, W) before center-bias weighting (self.alpha) and spatial log-softmax normalization.
        """
        # class implements __call__(), can be called via instances: conv1(..). Here a forward pass is executed on the input.
        x = F.relu(self.conv1(upsampled_features))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.conv4(x) # Last layer has no Relu.
        return blur41(x, self.sigma)

def blur41(x: torch.Tensor, sigma: torch.Tensor, taps: int = 41) -> torch.Tensor:
    """Apply a separable 2D Gaussian blur with a fixed-length kernel and replicate border padding.

    Constructs a normalized 1D Gaussian kernel of length taps (radius = taps // 2) parameterized by sigma,
    then applies two sequential 1D convolutions (vertical pass followed by horizontal pass) using
    replicate edge padding to prevent zero-padding border artifacts.

    Args:
        x: Input 4D tensor of shape (B, 1, H, W) representing raw pre-blur log-saliency logits.
        sigma: Learnable scalar torch.Tensor controlling the standard deviation (width) of the Gaussian kernel in grid pixels.
        taps: Odd integer specifying the 1D kernel length (default: 41, matching the fixed 41-tap filter compiled into the original TensorFlow .meta graphs).
    Returns:
        Gaussian-smoothed tensor of the same shape (B, 1, H, W) and dtype as x.
    """
    r = taps // 2 # Radius = 20 for taps=41 (From .meta files). // is floor integer division.
    # torch.arange(41) creates [0, 1, 2, ..., 40]. Subtracting r (20) shifts the center to 0, producing [-20, -19, ..., -1, 0, +1, ..., +19, +20].
    t = torch.arange(taps, device=x.device, dtype=x.dtype) - r # Pixel offset (distance) from the center tap (t=0). Shape is 1D tensor of 41 elements: [41].
    k = torch.exp(-(t ** 2) / (2 * sigma ** 2)) # 1D Gaussian bell curve weights. Shape: [41].
    k = k / k.sum() # Normalize so weights sum to 1 (preserves brightness).

    # Vertical blur.
    # Pads 20 rows on top and 20 rows on bottom by repeating the edge pixels (avoiding dark border (value = 0) artifacts),
    # leaving left/right untouched (0, 0, top=20, bottom=20).
    x = F.pad(x, (0, 0, r, r), mode="replicate")
    # k.view reshapes k (weights) into a vertical column kernel [1, 1, 41, 1] = [out_channels, in_channels, kH, kW].
    # F.conv2d blurs vertically (shrinking height back by 40 (the padding) to original H).
    x = F.conv2d(x, k.view(1, 1, -1, 1))

    # Horizontal blur. Same as Veritical, but now 20 columns on left and 20 columns on right (left=20, right=20, 0, 0).
    x = F.pad(x, (r, r, 0, 0), mode="replicate")
    # Reshapes k into a horizontal row kernel [1, 1, 1, 41] and blurs horizontally (returning [B, 1, H, W]).
    return F.conv2d(x, k.view(1, 1, 1, -1))

def _log_normalize(x: torch.Tensor) -> torch.Tensor:
    """Apply spatial log-softmax across (H, W) so each map represents a valid log-density.

    Subtracts logsumexp over all spatial locations (1, H, W) independently for each item in the batch,
    ensuring torch.exp(out).sum(dim=(1, 2, 3)) == 1.0 without floating-point overflow or underflow.

    Args:
        x: Unnormalized spatial log-logit tensor of shape (B, 1, H, W).
    Returns:
        Normalized log-density tensor of shape (B, 1, H, W) where the exponentiated
        values sum to 1.0 across all pixels for each batch element.
    """
    # Flatten (1, H, W) -> (H*W) = 1D vector of all pixels per batch item,
    # compute log-sum-exp across all pixels, and reshape to (B, 1, 1, 1) to broadcast.
    # Subtract logsumexp constant from x (every pixel) is equal to
    # dividing every pixel's unnormalised density by the total sum over the image.  
    return x - torch.logsumexp(x.flatten(1), 1).view(-1, 1, 1, 1)

class OfficialModel(nn.Module):
    """Base class for Kümmerer et al. (ICCV 2017) 10-head saliency models (DeepGaze II & ICF)."""

    feature_channels: int  # Subclasses must define (2560 for DeepGaze II, 30 for ICF).
    # The final resolution of the feature map entering the 1×1 readout network
    # relative to the original full-resolution (H, W) image.
    grid_downsample: int  # 4 for DeepGaze II, 8 for ICF.
    strict_load: bool = True

    def __init__(self, n_readouts: int = 10):
        super().__init__()
        self.readouts = nn.ModuleList([OfficialReadout(in_channels=self.feature_channels) for _ in range(n_readouts)])
    
    def _freeze_parameters(self) -> None:
        """Disable gradients across all backbone and readout parameters."""
        for p in self.parameters():
            p.requires_grad_(False)

    @classmethod
    def load(cls, path: str | Path) -> "OfficialModel":
        """Load a converted PyTorch .pt checkpoint onto CPU in deterministic eval mode.

        Args:
            path: Filesystem path to the converted .pt checkpoint dictionary containing "state_dict" and "n_readouts".
        Returns:
            An instantiated subclass of OfficialModel with all weights loaded and set to evaluation mode.
        """
        # Deserializes the .pt archive file from disk into Python objects,
        # remapping all saved tensors onto CPU RAM (so loading doesn't crash on machines without a CUDA GPU).
        # d is a Python object torch.save(...) originally wrote.
        # convert_icf_tf_checkpoint and convert_dg2_tf_checkpoint save 2 keys: {"state_dict": sd, "n_readouts": k}.
        d = torch.load(path, map_location="cpu")
        m = cls(d["n_readouts"]) # Initialize model (OfficialDeepGazeII or OfficialICF) with the correct number of readout heads.
        # Iterates over every key-value pair in d["state_dict"] and copies the tensor values into the matching
        # nn.Parameter or register_buffer inside the newly constructed model m.
        m.load_state_dict(d["state_dict"], strict=cls.strict_load) # strict_load=True: PyTorch raises a RuntimeError if d["state_dict"] is missing any expected layer key or contains unexpected extra keys.
        # Set to evaluation mode (disables dropout, batchnorm, etc.) and return the model instance.
        return m.eval() # Set m.training = False, returning m itself at the end.

    def features(self, image: torch.Tensor) -> torch.Tensor:
        """Extract (B, C, ceil(H/4), ceil(W/4)) backbone features from (B, 3, H, W) RGB 0..255."""
        raise NotImplementedError

    @torch.no_grad()
    def forward(self, image: torch.Tensor, log_centerbias: torch.Tensor, members: Iterable[int] | None = None, return_members: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute ensemble (and optionally per-head) log-density saliency maps at native resolution.

        Extracts shared backbone features on a '1 / grid_downsample' spatial grid,
        runs each selected readout head (1x1 convs -> Gaussian blur -> scaled log center-bias),
        upsamples each head's grid prediction back to (H, W) via nearest-neighbor block repetition,
        and combines the heads via an equal-weight log-space mixture (logsumexp).

        Args:
            image: Input RGB image batch of shape (B, 3, H, W) with float pixel values in [0, 255].
            log_centerbias: Normalized log-density center-bias prior of shape (B, 1, H, W).
            members: Optional iterable of readout head indices to evaluate (e.g., [0, 1, 2]).
                Defaults to None, which evaluates all len(self.readouts) heads (0..9).
            return_members: If True, return (ens, outs) containing both the ensemble map and all individual head maps.
                Otherwise return ens only.
        Returns:
            If return_members is False:
                ens: Ensemble log-density tensor of shape (B, H, W) normalized so exp(ens) sums to 1.0 over (H, W) for each image.
            If return_members is True:
                Tuple (ens, outs) where ens has shape (B, H, W) and outs has shape (K, B, H, W)
                containing the normalized log-density map for each of the K evaluated readout heads.
        """
        H, W = image.shape[-2:]
        g = self.grid_downsample # Coarse readout stride (4 for DeepGaze II, 8 for ICF).
        # Both feats (extracted feat grid) and cb_grid have the exact same downsampled (H_g, W_g) grid,
        # where H_g=ceil(H/g) and W_g=ceil(W/g).
        # Extract shared backbone features on the coarse (ceil(H/g), ceil(W/g)) grid.
        feats = self.features(image) # DeepGaze II: (B, 2560, ceil(H/4), ceil(W/4)). ICF: (B, 30, ceil(H/8), ceil(W/8)).
        # Center bias log-density on the coarse grid. Downsample log center-bias to the exact same coarse grid using TF-compatible SAME avg pooling.
        cb_grid = tf_avg_pool_same(log_centerbias, g) # DeepGaze II: (B, 1, ceil(H/4), ceil(W/4)). ICF: (B, 1, ceil(H/8), ceil(W/8)).

        members = range(len(self.readouts)) if members is None else members
        outs = []
        for k in members:
            ro = self.readouts[k] # The ReadoutNetwork instance.
            # Apply alpha-weighted center-bias log-density to the blurred 1x1 readout logits.
            # This is done element-wise due to the same grid dimension between feats and cb_grid.
            s = ro.saliency(feats) + ro.alpha * cb_grid # Shape: (B, 1, H_g, W_g).
            # Normalize to a valid log-probability distribution over the coarse grid.
            s = _log_normalize(s) # Shape: (B, 1, H_g, W_g).
            # Upsample coarse grid back to native (H, W) by repeating each cell into a g x g block and cropping padding.
            # .repeat_interleave(g, dim=2) duplicates every row g times along height (dim=2), turning height H_g into H_g * g.
            # .repeat_interleave(g, dim=3) duplicates every column g times along width (dim=3), turning width W_g into W_g * g.
            # Together, each single grid cell becomes a flat g × g block of identical values (nearest-neighbor upsampling).
            # Because H_g = ceil(H/g), H_g*g can be slightly larger than H. Slicing :H, :W trims off those extra padded pixels
            # on the bottom and right edges so s matches the exact input dimensions (B, 1, H, W).
            # It stays pixel-aligned because both downsampling and upsampling anchor at index (0, 0) (top-left)
            # with the exact same stride g, putting any padding exclusively on the bottom and right edges.
            s = s.repeat_interleave(g, dim=2).repeat_interleave(g, dim=3)[:, :, :H, :W] # Shape: (B, 1, H, W).
            # Re-normalize at full (H, W) resolution (accounts for cropped border blocks) and drop channel dim -> (B, H, W).
            # Upsampling might results in the log sum no longer 1, hence log normalise again.
            outs.append(_log_normalize(s)[:, 0]) # [:, 0] turns (B, 1, H, W) into (B, H, W).

        # Stack per-head log-densities -> (K, B, H, W). Each head was (B, H, W). 
        outs = torch.stack(outs)
        # In log-probability space, the ensemble prediction is the arithmetic average (equal-weight mixture) of the K probability maps.
        # torch.logsumexp(outs, 0) collapses axis 0 (the K heads). Subtracting is equal to dividing to K.
        ens = torch.logsumexp(outs, 0) - math.log(len(outs))
        return (ens, outs) if return_members else ens

    @torch.no_grad()
    def predict(self, image_rgb_uint8: np.ndarray, log_centerbias: np.ndarray) -> np.ndarray:
        """Predict a (H, W) float64 log-density map from a uint8 RGB image and log center-bias."""
        dev = next(self.parameters()).device
        img = torch.from_numpy(np.asarray(image_rgb_uint8, np.float32)).permute(2, 0, 1)[None].to(dev)
        cb = torch.from_numpy(np.asarray(log_centerbias, np.float32))[None, None].to(dev)
        return self(img, cb)[0].double().cpu().numpy()

# -------------------------- DeepGaze II --------------------------

def convert_dg2_tf_checkpoint(ckpt_prefix: str, out_path: str) -> str:
    """Read DeepGazeII.ckpt (.index + .data-*) and save a PyTorch state dict."""
    import tensorflow as tf

    r = tf.train.load_checkpoint(ckpt_prefix)
    sd = {}
    for b, n in enumerate(VGG_BLOCKS, start=1):
        for i in range(1, n + 1):
            w = r.get_tensor(f"features1/conv{b}/conv{b}_{i}/weights") # HWIO
            sd[f"vgg.conv{b}_{i}.weight"] = torch.from_numpy(w.transpose(3, 2, 0, 1).copy())
            sd[f"vgg.conv{b}_{i}.bias"] = torch.from_numpy(r.get_tensor(f"features1/conv{b}/conv{b}_{i}/biases"))
    k = 0
    while r.has_tensor(f"readout_network_{k}/conv2/weights"):
        p = f"readout_network_{k}"
        w1 = np.concatenate([r.get_tensor(f"{p}/conv1_part{j}/weights") for j in range(5)], axis=2)
        sd[f"readouts.{k}.conv1.weight"] = torch.from_numpy(w1.transpose(3, 2, 0, 1).copy())
        sd[f"readouts.{k}.conv1.bias"] = torch.from_numpy(r.get_tensor(f"{p}/conv1/biases"))
        for c in (2, 3):
            sd[f"readouts.{k}.conv{c}.weight"] = torch.from_numpy(
                r.get_tensor(f"{p}/conv{c}/weights").transpose(3, 2, 0, 1).copy()
            )
            sd[f"readouts.{k}.conv{c}.bias"] = torch.from_numpy(r.get_tensor(f"{p}/conv{c}/biases"))
        sd[f"readouts.{k}.conv4.weight"] = torch.from_numpy(
            r.get_tensor(f"{p}/conv4/weights").transpose(3, 2, 0, 1).copy()
        )
        sd[f"readouts.{k}.alpha"] = torch.tensor(float(r.get_tensor(f"saliency_map_{k}/alpha")))
        sd[f"readouts.{k}.sigma"] = torch.tensor(float(r.get_tensor(f"saliency_map_{k}/sigma")))
        k += 1
    torch.save({"state_dict": sd, "n_readouts": k}, out_path)
    return out_path


class VGG19(nn.Module):
    """Caffe-style VGG-19 feature backbone matching DeepGaze II's TensorFlow graph."""

    def __init__(self):
        super().__init__()
        cin = 3
        for b, n in enumerate(VGG_BLOCKS, start=1):
            for i in range(1, n + 1):
                setattr(self, f"conv{b}_{i}", nn.Conv2d(cin, VGG_CHANNELS[b - 1], 3, padding=1))
                cin = VGG_CHANNELS[b - 1]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        out = {}
        for b, n in enumerate(VGG_BLOCKS, start=1):
            for i in range(1, n + 1):
                x = getattr(self, f"conv{b}_{i}")(x)
                out[f"conv{b}_{i}"] = x
                x = F.relu(x)
                out[f"relu{b}_{i}"] = x
            if b == 5:
                break
            x = F.max_pool2d(x, 2, 2, ceil_mode=True)  # TF SAME max pooling.
        return [out[l] for l in FEATURE_LAYERS]

class OfficialDeepGazeII(OfficialModel):
    """Official 10-head DeepGaze II model ported from DeepGazeII.ckpt."""

    feature_channels = 2560
    grid_downsample = 4
    strict_load = True
    
    def __init__(self, n_readouts: int = 10):
        super().__init__(n_readouts=n_readouts)
        self.vgg = VGG19()
        self.register_buffer("bgr_mean", torch.tensor(BGR_MEAN).view(1, 3, 1, 1), persistent=False)
        self._freeze_parameters()

    def features(self, image: torch.Tensor) -> torch.Tensor:
        """image: (B,3,H,W) float RGB 0..255 -> 2560-ch VGG-19 features on the 1/4 grid."""
        H, W = image.shape[-2:]
        half = tf_avg_pool_same(image, 2)
        x = half[:, [2, 1, 0]] - self.bgr_mean
        h4, w4 = math.ceil(math.ceil(H / 2) / 2), math.ceil(math.ceil(W / 2) / 2)
        feats = []
        for f in self.vgg(x):
            f = f.repeat_interleave(8, dim=2).repeat_interleave(8, dim=3)
            assert f.shape[2] >= h4 and f.shape[3] >= w4
            feats.append(f[:, :, :h4, :w4])
        return torch.cat(feats, 1)


# -------------------------- ICF --------------------------

ICF_SIGMAS = (5.0, 10.0, 20.0, 40.0, 80.0)
ICF_KERNEL_TAPS = 171  # radius = 85

# Exact empirical MIT1003 PCA color matrix from ICF.ckpt.meta (features1/color_pca/Tensordot/b).
ICF_PCA_COLOR_MATRIX = (
    (0.400527, -0.815742, 0.417306),
    (-0.727594, -0.006323, 0.685978),
    (-0.556942, -0.578382, -0.596062),
)

def _icf_gaussian_kernel_1d(sigma: float, taps: int = ICF_KERNEL_TAPS) -> torch.Tensor:
    """Create the exact 171-tap normalized 1D Gaussian kernel from ICF.ckpt.meta."""
    r = taps // 2
    t = torch.arange(taps, dtype=torch.float32) - r
    k = torch.exp(-(t ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()

def _icf_separable_blur171(x: torch.Tensor, kernel_1d: torch.Tensor) -> torch.Tensor:
    """Separable 171-tap Gaussian blur with replicate border padding matching ICF.ckpt.meta."""
    C = x.shape[1]
    r = kernel_1d.numel() // 2
    kv = kernel_1d.to(device=x.device, dtype=x.dtype).view(1, 1, -1, 1).expand(C, 1, -1, 1)
    kh = kernel_1d.to(device=x.device, dtype=x.dtype).view(1, 1, 1, -1).expand(C, 1, 1, -1)
    x = F.pad(x, (0, 0, r, r), mode="replicate")
    x = F.conv2d(x, kv, groups=C)
    x = F.pad(x, (r, r, 0, 0), mode="replicate")
    return F.conv2d(x, kh, groups=C)

def tf_max_pool_same(x: torch.Tensor, k: int) -> torch.Tensor:
    """TF MaxPool (kernel=stride=k, padding='SAME') with asymmetric -inf border padding."""
    pt, pb = _same_pads(x.shape[-2], k)
    pl, pr = _same_pads(x.shape[-1], k)
    if pt or pb or pl or pr:
        x = F.pad(x, (pl, pr, pt, pb), value=float("-inf"))
    return F.max_pool2d(x, kernel_size=k, stride=k)

def _gaussian_kernel_1d(sigma: float, radius: int | None = None) -> torch.Tensor:
    """Create a normalized 1D Gaussian kernel matching TensorFlow's pyramid/blur kernels."""
    if radius is None:
        radius = max(1, int(math.ceil(3.0 * sigma)))
    t = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k = torch.exp(-(t ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()

def _separable_gaussian_blur(x: torch.Tensor, kernel_1d: torch.Tensor, pad_mode: str = "replicate") -> torch.Tensor:
    """Apply separable 1D Gaussian blur channel-wise across (B, C, H, W)."""
    C = x.shape[1]
    r = kernel_1d.numel() // 2
    kv = kernel_1d.to(device=x.device, dtype=x.dtype).view(1, 1, -1, 1).expand(C, 1, -1, 1)
    kh = kernel_1d.to(device=x.device, dtype=x.dtype).view(1, 1, 1, -1).expand(C, 1, 1, -1)
    if pad_mode == "zero":
        x = F.conv2d(x, kv, padding=(r, 0), groups=C)
        return F.conv2d(x, kh, padding=(0, r), groups=C)
    x = F.pad(x, (0, 0, r, r), mode=pad_mode)
    x = F.conv2d(x, kv, groups=C)
    x = F.pad(x, (r, r, 0, 0), mode=pad_mode)
    return F.conv2d(x, kh, groups=C)

class ICFFeatureExtractor(nn.Module):
    """30-channel Intensity Contrast Features (ICF) extractor ported 1:1 from ICF.ckpt.meta.

    Exact TensorFlow graph pipeline:
        1. 2x2 SAME average pooling (downscale/AvgPool2D/AvgPool) -> half resolution
        2. Scale & center: x / 256.0 - 0.5
        3. Project onto empirical MIT1003 PCA color axes (tensordot(x, M_pca, axes=[[3], [0]]))
        4. For each of the 3 PCA color channels, compute at full half-res across
        sigmas = (5, 10, 20, 40, 80) with fixed 171-tap replicate-padded Gaussian filters:
           - 5 local intensity maps: I_s = G_s * C
           - 5 local contrast maps:  V_s = G_s * (C - I_s)^2
         Channel order (30 ch): [c0_int(5), c0_con(5), c1_int(5), c1_con(5), c2_int(5), c2_con(5)]
        5. 4x4 SAME max pooling (features1/MaxPool2D/MaxPool) -> 1/8 readout grid
    """

    def __init__(self, sigmas: tuple[float, ...] = ICF_SIGMAS, taps: int = ICF_KERNEL_TAPS):
        super().__init__()
        self.sigmas = sigmas
        # Stored in TF `tensordot` layout `(in_rgb=3, out_pca=3)`
        self.register_buffer("color_matrix", torch.tensor(ICF_PCA_COLOR_MATRIX, dtype=torch.float32))
        for i, sigma in enumerate(sigmas):
            self.register_buffer(f"kernel_{i}", _icf_gaussian_kernel_1d(sigma, taps=taps))
    
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Extract `(B, 30, ceil(ceil(H/2)/4), ceil(ceil(W/2)/4))` ICF features from RGB `0..255`."""
        # 1. 2x2 SAME average pooling + normalization (`x / 256.0 - 0.5`)
        half = tf_avg_pool_same(image, 2) / 256.0 - 0.5

        # 2. Project RGB onto the 3 MIT1003 PCA axes: `out[b, j, h, w] = sum_i half[b, i, h, w] * M[i, j]`
        pca = torch.einsum("bihw,ij->bjhw", half, self.color_matrix)

        # 3. Compute 5 intensity + 5 contrast maps per PCA channel
        per_channel_feats = []
        for c_idx in range(3):
            ch = pca[:, c_idx : c_idx + 1]  # (B, 1, H/2, W/2)
            intensities = []
            contrasts = []
            for s_idx in range(len(self.sigmas)):
                k1d = getattr(self, f"kernel_{s_idx}")
                lowpass = _icf_separable_blur171(ch, k1d)
                contrast = _icf_separable_blur171((ch - lowpass) ** 2, k1d)
                intensities.append(lowpass)
                contrasts.append(contrast)
            per_channel_feats.extend(intensities + contrasts)

        feats_half = torch.cat(per_channel_feats, dim=1)  # (B, 30, H/2, W/2)

        # 4. 4x4 SAME max pooling -> 1/8 readout grid
        return tf_max_pool_same(feats_half, 4)

def convert_icf_tf_checkpoint(ckpt_prefix: str, out_path: str) -> str:
    """Read ICF.ckpt (.index + .data-*) and ICF.ckpt.meta, save a PyTorch state dict"""
    
    import tensorflow as tf

    r = tf.train.load_checkpoint(ckpt_prefix)
    sd = {}

    # 1. Extract all 10 readout heads (30 -> 16 -> 32 -> 2 -> 1) and finalizer parameters.
    k = 0
    while r.has_tensor(f"readout_network_{k}/conv2/weights"):
        p = f"readout_network_{k}"
        w1 = r.get_tensor(f"{p}/conv1_part0/weights")  # [1, 1, 30, 16] HWIO.
        sd[f"readouts.{k}.conv1.weight"] = torch.from_numpy(w1.transpose(3, 2, 0, 1).copy())
        sd[f"readouts.{k}.conv1.bias"] = torch.from_numpy(r.get_tensor(f"{p}/conv1/biases"))
        for c in (2, 3):
            sd[f"readouts.{k}.conv{c}.weight"] = torch.from_numpy(
                r.get_tensor(f"{p}/conv{c}/weights").transpose(3, 2, 0, 1).copy()
            )
            sd[f"readouts.{k}.conv{c}.bias"] = torch.from_numpy(r.get_tensor(f"{p}/conv{c}/biases"))
        sd[f"readouts.{k}.conv4.weight"] = torch.from_numpy(
            r.get_tensor(f"{p}/conv4/weights").transpose(3, 2, 0, 1).copy()
        )
        sd[f"readouts.{k}.alpha"] = torch.tensor(float(r.get_tensor(f"saliency_map_{k}/alpha")))
        sd[f"readouts.{k}.sigma"] = torch.tensor(float(r.get_tensor(f"saliency_map_{k}/sigma")))
        k += 1

    # 2. Extract exact PCA color matrix from ICF.ckpt.meta GraphDef.
    meta_path = ckpt_prefix + ".meta"
    tf.compat.v1.disable_eager_execution()
    g = tf.Graph()
    with g.as_default():
        tf.compat.v1.train.import_meta_graph(meta_path, clear_devices=True)
        op = g.get_operation_by_name("features1/color_pca/Tensordot/b")
        mat = tf.make_ndarray(op.get_attr("value")).astype(np.float32).copy()
        sd["features_extractor.color_matrix"] = torch.from_numpy(mat)

    torch.save({"state_dict": sd, "n_readouts": k}, out_path)
    print(f"Saved converted ICF checkpoint ({k} heads, {len(sd)} tensors) to {out_path}")
    return out_path

class OfficialICF(OfficialModel):
    """Official 10-head Intensity Contrast Features (ICF) model ported from ICF.ckpt."""

    feature_channels = 30
    grid_downsample = 8
    strict_load = False

    def __init__(self, n_readouts: int = 10):
        super().__init__(n_readouts=n_readouts)
        self.features_extractor = ICFFeatureExtractor()
        self._freeze_parameters()

    def features(self, image: torch.Tensor) -> torch.Tensor:
        """image: (B,3,H,W) float RGB 0..255 -> 30-ch ICF features on the 1/4 grid."""
        return self.features_extractor(image)


# -------- Shared Utilities (Center-Bias Rescaling, TF Reference Runner, File Collector) --------

def centerbias_for_image(template, shape: tuple[int, int]) -> np.ndarray:
    """Rescale and renormalize the 2D log-density center-bias template to a target image shape.

    Follows Kümmerer et al.'s official preprocessing recipe https://github.com/matthias-k/DeepGaze/blob/main/Examples.ipynb:
    resizes the fixed 1024 x 1024 spatial center-bias prior to (H, W) using nearest-neighbor interpolation (order=0),
    then subtracts logsumexp so that exp(cb) sums to 1.0 across all pixels of the resized grid.

    Args:
        template: Loaded 2D NumPy array (e.g., shape (1024, 1024)) containing log-density prior values,
            or a filesystem path (str or Path) to centerbias.npy.
        shape: Target spatial dimensions (H, W) matching the stimulus image.
    Returns:
        2D np.ndarray of shape (H, W) containing normalized log-density values such that np.sum(np.exp(cb)) == 1.0.
    """
    from scipy.ndimage import zoom
    from scipy.special import logsumexp

    if isinstance(template, str):
        template = np.load(template)

    H, W = shape
    # Resizes the fixed (1024,1024) cb_template to match the exact (H,W) of the stimulus using nearest-neighbor interpolation.
    cb = zoom(template, (H / template.shape[0], W / template.shape[1]), order=0, mode="nearest")
    # Renormalizes the resized 2D array in log space so that the sum of weights = 1.
    return cb - logsumexp(cb)

def run_tf_model(ckpt_prefix: str, images: list[np.ndarray], log_centerbiases: list[np.ndarray]) -> list[np.ndarray]:
    """Run a released TensorFlow model (`DeepGazeII.ckpt` or `ICF.ckpt`) as the authors intended.

    Args:
        images: list of (H,W,3) RGB arrays.
        log_centerbiases: list of (H,W).
    Returns:
        List of (H,W) arrays.
    """
    import tensorflow as tf

    tf.compat.v1.disable_eager_execution()
    g = tf.Graph()
    out = []
    with g.as_default():
        saver = tf.compat.v1.train.import_meta_graph(ckpt_prefix + ".meta")
        inp = g.get_collection("input_tensor")[0]
        cbt = g.get_collection("centerbias_tensor")[0]
        ld = g.get_collection("log_density")[0]
        with tf.compat.v1.Session(graph=g) as sess:
            saver.restore(sess, ckpt_prefix)
            for img, cb in zip(images, log_centerbiases):
                r = sess.run(ld,
                    {
                        inp: np.asarray(img, np.float32)[None],
                        cbt: np.asarray(cb, np.float32)[None, :, :, None]
                    },
                )
                out.append(r[0, :, :, 0].astype(np.float64))
    return out

def collect_official_files(src_dir: str, dst_dir: str) -> str:
    """Copy uploaded checkpoint files (whatever Drive/browser renamed them to) into dst_dir
    with the names TensorFlow expects: <name>.ckpt.index / .data-00000-of-00001 / .meta.
    """
    import glob
    import os
    import re
    import shutil

    os.makedirs(dst_dir, exist_ok=True)
    found = {}
    for f in glob.glob(os.path.join(src_dir, "*")):
        b = os.path.basename(f)
        name = "DeepGazeII" if "deepgaze" in b.lower() else ("ICF" if "icf" in b.lower() else None)
        if "centerbias" in b.lower() and b.endswith(".npy"):
            shutil.copy(f, os.path.join(dst_dir, "centerbias.npy"))
            found["centerbias"] = True
            continue
        if name is None:
            continue
        for ext in ["index", "meta", "data-00000-of-00001"]:
            if re.search(re.escape(ext) + r"$", b):
                dst = os.path.join(dst_dir, f"{name}.ckpt.{ext}")
                shutil.copy(f, dst)
                found[(name, ext)] = True
    for name in ["DeepGazeII", "ICF"]:
        have = [e for e in ["index", "meta", "data-00000-of-00001"] if (name, e) in found]
        print(f"{name}: {'complete' if len(have) == 3 else 'MISSING ' + str(set(['index', 'meta', 'data-00000-of-00001']) - set(have))}")
    print("centerbias.npy:", "ok" if "centerbias" in found else "MISSING")
    return dst_dir
