"""
Fixed (frozen) normalized VGG-19 feature space, Sec. 3.1.

Two sources:
  * 'gatys'       : vgg_conv.pth, the normalized VGG-19 of Gatys et al. (ref. [13] of
                    the paper). This *is* the network the paper used (converted from Caffe).
  * 'torchvision' : torchvision's ImageNet VGG-19, normalized here.

Why the torchvision normalization is equivalent: Gatys' normalization rescales the
filters of layer l so that each ReLU output channel has unit mean, compensating in
layer l+1. Because ReLU is positively homogeneous, the result is that every channel
of every layer equals the original activation divided by that channel's mean ReLU
activation. So dividing the original conv5_x / relu5_x channels by the mean of the
corresponding relu5_x channel gives exactly the normalized features. The only
difference is the image set the means are computed on (ImageNet in the paper; here
natural SALICON/COCO training images).
"""
import os
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# The exact number of convolutional layers inside each of the 5 blocks of VGG-19:
# Block 1: conv1_1, conv1_2. Block 2: conv2_1, conv2_2. Block 3: conv3_1, conv3_2, conv3_3, conv3_4.
# Block 4: conv4_1, conv4_2, conv4_3, conv4_4. Block 5: conv5_1, conv5_2, conv5_3, conv5_4.
# NoteL: In the VGG19 architecture, at the end of every block is a max pooling layer. The last 3 fully connected (FC) layers has been stripped away (Kümmerer et al., 2017).
BLOCKS = [2, 2, 4, 4, 4]

# The exact number of output channels (feature maps) produced by every convolutional layer inside each corresponding block.
# Input channels consist of 3 channels: RGB or BGR.
# Block 1: All layers output 64 channels. Block 2: All layers output 128 channels. Block 3: All layers output 256 channels.
# Block 4: All layers output 512 channels. Block 5: All layers output 512 channels.
# Block 5 consist of 5 layers selected to be DeepGaze II's feature space.
CHANNELS = [64, 128, 256, 512, 512]

def _layer_names():
    """
    Returns the ordered list of all 16 VGG-19 conv layer names ('conv1_1'..'conv5_4').
    """
    names = []
    # Loop over blocks 1 to 5 (b = block index, n = number of conv layers in that block)
    for b, n in enumerate(BLOCKS, start=1):
        # Loop over each layer inside block b (1-indexed to match VGG naming)
        for i in range(1, n + 1):
            names.append(f"conv{b}_{i}") # e.g., "conv1_1", "conv1_2", ..., "conv5_4"
    return names

# The ordered list of all 16 VGG-19 conv layer names ('conv1_1'..'conv5_4').
CONV_NAMES = _layer_names()


# Torch.nn.Module is the base class for all neural network components in PyTorch.
# Inherits from it so PyTorch can automatically track, move, save, and manage all tensors inside the model.
# A tensor is a multi-dimensional array of data with a uniform data type.
class NormalizedVGG19(nn.Module):
    """
    Builds the VGG-19 convolutional skeleton (conv1_1 through conv5_4).
    Registers non-trainable buffers for per-channel activation scaling and color-space normalization, computes the early-exit stopping point,
    and freezes all network weights so VGG acts as a fixed feature extractor.
    """
    """VGG-19 up to conv5_4/relu5_4. Returns the requested layers concatenated."""

    def __init__(self, layers=("conv5_1", "relu5_1", "relu5_2", "conv5_3", "relu5_4"), source="gatys"):
        # Initialize the parent PyTorch nn.Module machinery (parameter/buffer tracking, .to(), .eval())
        super().__init__()

        # Store the requested output layer names as an immutable tuple (default: the 5 selected layers from the paper). Prevent modification.
        self.layers = tuple(layers)
        self.source = source

        # Build the skeleton of 16 VGG-19 convolutional layers.
        self._build_backbone()
        # Register per-channel multipliers to enforce unit-mean feature maps (per DeepGaze II Sec. 3.1).
        self._register_channel_scales()
        # Register published ImageNet-1K color mean/std constants for input preprocessing.
        self._register_input_stats(source)

        # Compute integer code of the deepest layer needed (e.g., 'relu5_4' -> block 5 * 10 + layer 4 = 54) for early exit.
        self.last_needed = max(int(lay[-3]) * 10 + int(lay[-1]) for lay in self.layers)  # e.g. 54

        # Freeze all VGG parameters so backprop never updates them during readout network training.
        for p in self.parameters():
            p.requires_grad_(False)
    
    def _build_backbone(self):
        """Build and attach all 16 VGG-19 3x3 convolutional layers (conv1_1 through conv5_4)."""
        # Input channels. Input image starts with 3 color channels (RGB or BGR).
        in_ch = 3

        # Build the empty structural skeleton (placeholder tensors) of the VGG-19 network.
        # Build and connect all 16 VGG-19 3x3 convolutional layers (conv1_1 through conv5_4) sequentially across the 5 blocks,
        # updating channel widths from 3 -> 64 -> 128 -> 256 -> 512 accordingly.
        for b, n in enumerate(BLOCKS, start=1):
            out_ch = CHANNELS[b - 1]  # Output channel width stays constant for all layers in block b.
            # Loop over each conv layer in block b (1-based index: i = 1,...,n).
            for i in range(1, n + 1):
                # Creates one complete 2D convolutional layer, with parameters described in the paper (Simonyan & Zisserman, 2015):
                # 3x3 conv filter, stride=1, padding=1 (preserves spatial HxW).
                conv_layer = nn.Conv2d(in_channels=in_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1)
                setattr(self, f"conv{b}_{i}", conv_layer) # Equivalent to self.convx_x = conv_layer.
                # Update input channels so the next layer expects the output channel width of the current block (64 -> 128 -> 256 -> 512).
                in_ch = out_ch # Must stay inside.

    def _register_channel_scales(self):
        """Register non-trainable 512-channel multipliers (1.0 if pre-normalized, else 1/mean) for unit-mean activations."""
        # Each filter is rescaled to unit mean (Kümmerer et al., 2017).

        # For each of the 5 extracted layers, create a NON-trainable 512-channel multiplier vectors:
        # (1.0 if pre-normalized (gatys/official), else 1/mean (torchvision)) to enforce unit-mean activations.
        # Registered as buffers so PyTorch moves/saves them with the model without updating them during training.
        for lay in self.layers:
            self.register_buffer(f"scale_{lay}", torch.ones(512))

    def _register_input_stats(self, source):
        """
        Register published ImageNet-1K color mean and std buffers for Caffe (BGR) or PyTorch (RGB) preprocessing: input pixel normalization.

        Aligns incoming 3-channel (B, C, H, W) images with the brightness baseline and scale the pretrained VGG-19 filters expect (preventing misfired convolutions and ReLUs).
        B(atch)=#images, C(hannels)=3 (RGB/BGR), H(eight) and W(idth) of the images.
        Buffers are shaped (1, 3, 1, 1) to broadcast per-channel across batch and space.

        Args:
            source (str): "gatys"/"official" (Caffe BGR, 0..255) or "torchvision" (RGB, 0..1).
        """
        # Configure input color-channel mean and std buffers depending on Caffe vs. PyTorch convention.
        # on ImageNet (ILSVRC 2012) published numbers.
        if source in ("gatys", "official"):
            # Caffe convention: BGR channel order on 0..255 scale (stored divided by 255; preprocess() multiplies by 255).
            # Channel MEAN. ImageNet-1K BGR channel means (scaled to [0,1]):
            #   'official': exact IEEE-754 float32 constants [103.94, 116.78, 123.68] extracted from the official TensorFlow DeepGaze II graph.
            #   'gatys': Caffe ImageNet BGR means [103.939, 116.779, 123.680] divided by 255 already.
            mean = (
                [103.94000244140625 / 255, 116.77999877929688 / 255, 123.68000030517578 / 255]
                if source == "official"
                else [0.40760392, 0.45795686, 0.48501961]
            )
            # Reshape (3,) -> (1, 3, 1, 1) so PyTorch broadcasts each BGR channel mean across (Batch, Channel, Height, Width).
            self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
            # Store std=1.0 because Caffe models only subtract the mean on 0..255 scale pixels and never divide by std.
            self.register_buffer("std", torch.ones(1, 3, 1, 1))
        else:
            # Standard PyTorch torchvision ImageNet-1K RGB channel means (computed independently by FAIR on [0, 1] scale).
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            # Standard PyTorch torchvision ImageNet-1K RGB channel standard deviations for (x - mean) / std.
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    
    # ----------------------------Load Pretrained Weights: Gatys, Official or TorchVision--------------------------------

    def load_gatys(self, path):
        """Load Leon Gatys' pre-normalized VGG-19 weights from disk.

        Expected checkpoint structure (flat state_dict):
            {
                "conv1_1.weight": Tensor(64, 3, 3, 3),
                "conv1_1.bias":   Tensor(64,),
                ...
                "conv5_4.weight": Tensor(512, 512, 3, 3),
                "conv5_4.bias":   Tensor(512,),
                # Optional classifier keys ("fc6.weight", "fc7.bias", etc.) are ignored.
            }
        """
        # Load flat state_dict onto CPU (maps key -> tensor directly at top level).
        sd = torch.load(path, map_location="cpu")
        # Keep only weights/biases belonging to the 16 convolutional layers in CONV_NAMES (discarding FC layers if present).
        own = {k: v for k, v in sd.items() if k.split(".")[0] in CONV_NAMES}
        # Load weights into this module; strict=False allows our registered buffers (scale_*, mean, std) to remain untouched.
        missing, unexpected = self.load_state_dict(own, strict=False)
        # Filter out expected non-weight buffers from the missing list.
        missing = [m for m in missing if not m.startswith("scale_") and m not in ("mean", "std")]
        # Verify that every single conv1_1..conv5_4 weight and bias was successfully loaded.
        assert not missing, f"missing VGG weights: {missing}"

    def load_official(self, path):
        """Load pre-normalized VGG-19 weights from the converted official DeepGaze II checkpoint.

        Expected checkpoint structure (nested wrapper dict with 'vgg.' prefix):
            {
                "state_dict": {
                    "vgg.conv1_1.weight": Tensor(64, 3, 3, 3),
                    "vgg.conv1_1.bias":   Tensor(64,),
                    ...
                    "vgg.conv5_4.weight": Tensor(512, 512, 3, 3),
                    "vgg.conv5_4.bias":   Tensor(512,),
                    # Other DeepGaze II readout keys ("readout.*", "centerbias", etc.) are ignored.
                },
                # Optional metadata keys ("epoch", "arch", etc.) at top level.
            }
        """
        # Unwrap the outer checkpoint dict and grab the nested 'state_dict'.
        d = torch.load(path, map_location="cpu")["state_dict"]
        # Keep keys starting with 'vgg.' and strip the 'vgg.' prefix ("vgg.conv1_1.weight" -> "conv1_1.weight").
        own = {k[len("vgg."):]: v for k, v in d.items() if k.startswith("vgg.")}
        # Load weights into this module with strict=False (since buffers aren't in the checkpoint).
        missing, unexpected = self.load_state_dict(own, strict=False)
        # Exclude our internal normalization buffers from the missing-keys check.
        missing = [m for m in missing if not m.startswith("scale_") and m not in ("mean", "std")]
        # Strictly verify all 16 conv layers matched with zero missing or leftover keys.
        assert not missing and not unexpected, (missing, unexpected)

    def load_torchvision(self):
        """Load standard ImageNet-1K VGG-19 weights from torchvision (requires set_normalization() afterward).

        Expected torchvision structure (anonymous sequential nn.Sequential, no named conv1_1..conv5_4):
            tv.features = Sequential(
                [0] Conv2d(3, 64)   -> mapped to CONV_NAMES[0]  ("conv1_1")
                [1] ReLU()          -> skipped
                [2] Conv2d(64, 64)  -> mapped to CONV_NAMES[1]  ("conv1_2")
                [3] ReLU()          -> skipped
                [4] MaxPool2d()     -> skipped
                ...
                [34] Conv2d(512, 512) -> mapped to CONV_NAMES[15] ("conv5_4")
                [35] ReLU()           -> skipped
                [36] MaxPool2d()      -> skipped
            )
        """
        # Import torchvision lazily so it isn't required when using 'official' or 'gatys' weights.
        import torchvision
        # Download/load standard ImageNet-1K pretrained VGG-19 from torchvision.
        tv = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1)
        # Filter out ReLU and MaxPool2d layers, keeping only the 16 nn.Conv2d layers in sequential order.
        convs = [m for m in tv.features if isinstance(m, nn.Conv2d)]
        # Sanity check that all 16 conv layers were found.
        assert len(convs) == 16
        # Copy weights and biases 1-to-1 from torchvision's indexed convs into our named conv{b}_{i} modules.
        for name, m in zip(CONV_NAMES, convs):
            getattr(self, name).weight.data.copy_(m.weight.data)
            getattr(self, name).bias.data.copy_(m.bias.data)

    # ----------------------------PreProcess Input, Forward Pass & Layers Extraction--------------------------------
    
    def preprocess(self, x_uint8):
        """Convert raw uint8 RGB image batches into the exact float32 tensor expected by conv1_1.
        Translate raw human-readable image arrays (uint8 RGB in (B, H, W, 3)) into the exact float32 (B, C, H, W) tensor layout,
        color order, and numerical scale that PyTorch's nn.Conv2d and the pretrained VGG-19 filters were calibrated to expect.
        Ready to enter conv1_1.

        Handles channel reordering, dtype conversion, and source-specific normalization:
            "gatys" / "official" (Caffe): RGB -> BGR, subtracts BGR mean, scales to 0..255.
            "torchvision" (PyTorch): Keeps RGB, scales to [0,1], applies (x - mean) / std.

        Args:
            x_uint8 (torch.Tensor): Raw RGB image batch of shape (B, H, W, 3) with dtype uint8 and pixel values in 0..255.

        Returns:
            torch.Tensor: Preprocessed float32 tensor of shape (B, 3, H, W) ready for conv1_1.
        """
        # Reorder (.permute) tensor from (B, H, W, C) to PyTorch's (B, C, H, W), cast to float32 (.float), and scale [0,255] -> [0.0,1.0].
        # nn.Conv2d expect C(color channels) in axis 1.
        x = x_uint8.permute(0, 3, 1, 2).float() / 255.0

        # Branch preprocessing based on Caffe vs. PyTorch input expectations.
        # self.mean and self.std are defined in _register_input_stats().
        if self.source in ("gatys", "official"):
            # Swap channel order from RGB [0,1,2] to BGR [2,1,0] as required by Caffe models. Reorder axis 1 (the color channels).
            x = x[:, [2, 1, 0]]
            # Subtract Caffe BGR mean and scale back to 0..255 pixel range.
            x = (x - self.mean) * 255.0
        else:
            # Standard PyTorch RGB normalization: subtract mean and divide by std.
            x = (x - self.mean) / self.std

        # Returns the (B, 3, H, W) float32 tensor ready to enter conv1_1.
        return x

    def _raw(self, x, selected_layers):
        """Run a forward pass through VGG-19 and collect unscaled feature maps for 5 selected layers.
        This method separates feature extraction from channel scaling so two different callers can reuse the exact same forward pass.

        Executes blocks 1..5 sequentially, capturing pre-ReLU (conv{b}_{i}) and/or post-ReLU (relu{b}_{i}) activations on demand.
        Exits early as soon as all requested layers are collected so unused deeper layers and pooling steps are never computed.

        Args:
            x (torch.Tensor): Normalized input tensor of shape (B, 3, H, W) from :meth:preprocess.
            selected_layers (Iterable[str]): Layer names to extract (e.g., ("conv5_1", "relu5_1", ...)).

        Returns:
            dict[str, torch.Tensor]: Mapping from each requested layer name in 5 selected layers to its unscaled 4D feature map (B, C, H', W').
        """
        # Dictionary to store the requested intermediate layer tensors.
        out = {}

        # Iterate through VGG blocks 1 to 5, 1-indexed.
        for b, n in enumerate(BLOCKS, start=1):
            # Iterate through each conv layer inside block b, 1-indexed.
            for i in range(1, n + 1):
                # Apply the 3x3 convolution: dot products. self.conv{b}_{i} is a function that applies the filters on the input x. This call nn.Conv2d.forward(x).
                x = getattr(self, f"conv{b}_{i}")(x)
                # If the pre-ReLU 'conv{b}_{i}' activation is requested (e.g., conv5_1, conv5_3), save it.
                if f"conv{b}_{i}" in selected_layers:
                    out[f"conv{b}_{i}"] = x
                # Apply element-wise ReLU non-linearity: max(0, x). Allocates a new tensor, hence pre-ReLU x stays untouched. F is an imported lib.
                x = F.relu(x)
                # If the post-ReLU 'relu{b}_{i}' activation is requested (e.g., relu5_1, relu5_2, relu5_4), save it.
                if f"relu{b}_{i}" in selected_layers:
                    out[f"relu{b}_{i}"] = x
                
                # Early exit: stop immediately once we reach the deepest required layer and have collected all selected layers outputs.
                if b * 10 + i >= self.last_needed and all(w in out for w in selected_layers):
                    return out
            
            # After finishing all conv+relu layers in block b, downsample H and W by 2x using ceil_mode=True (matches Tensorflow (TF) 'SAME' pooling).
            # 2x2 window, stride = 2 (halve the size). ceil_mode=True rounds odd spatial dimensions up (e.g., 15 -> 8, instead of 7).
            x = F.max_pool2d(input=x, kernel_size=2, stride=2, ceil_mode=True)  # TF 'SAME' pooling as in the released graph, obtained from the checkpoints.
        
        # Fallback return. Return dictionary of collected feature maps.
        return out
    
    # (Torch Vision Only) Measure Per-Channel (512) Mean
    @torch.no_grad()  # Disable autograd during dataset statistics pass. Keeps GPU memory flat across thousands images.
    def relu_means(self, image_batches):
        """Compute dataset-wide per-channel mean activations across all Block-5 ReLU layers.

        Unlike "gatys" and "official" weights, whose convolutional filters were already rescaled offline so every channel has unit mean activation,
        standard "torchvision" weights have unnormalized channel magnitudes. This method measures each channel's average post-ReLU response
        over a calibration dataset so :meth:`set_normalization` can equalize them.

        Args:
            image_batches (Iterable[torch.Tensor]): Iterable yielding (B, H, W, 3) uint8 RGB batches.

        Returns:
            dict[str, torch.Tensor]: Mapping {"relu5_1": ..., "relu5_2": ..., "relu5_3": ..., "relu5_4": ...}
            to 1D float64 CPU tensors of shape (512,) containing per-channel mean activations.
        """
        # Specify all four Block-5 ReLU layers whose channel means are needed for normalization.
        relu_layers = {f"relu5_{i}" for i in range(1, 5)}

        # Accumulated sum of avgs (a scalar) for each of 512 channels.
        # A dictionary of 1D zero tensors of shape (512,) (one slot per channel) on the CPU for each of the 4 layers.
        # float64 avoids floating-point precision loss over many batches.
        sums = {lay: torch.zeros(512, dtype=torch.float64) for lay in relu_layers}

        # Counter. Track total number of images processed.
        count = 0
        # Loop over batches of (B, H, W, 3) uint8 images. xb = 1 batch.
        for xb in image_batches:
            # Preprocess batch and extract relu5_1..relu5_4 activations. Converts xb into a normalized (B, 3, H, W) float32 tensor.
            out = self._raw(self.preprocess(xb), relu_layers) # Forward pass with unscaled (B, 512, H', W') feature maps.
            # For each layer, average spatially over (H, W), sum across the batch, and add to running CPU accumulator.
            for lay in relu_layers:
                # Use float64 (.double) for precision.
                # Averages (.mean) each feature map across its spatial grid (H', W'), (B, 512, H', W') -> (B, 512). So for each feature map, all pixels are avg together into a scalar.
                # Sums (.sum) across the batch dimension B (axis 0), (B, 512) -> (512,). Sum entry-wise across all images, resulting a vector of 512 entries.
                # Moves the 512-entry vector from GPU to CPU. Then accumulate channel-wise (entry-wise).
                sums[lay] += out[lay].double().mean(dim=(2, 3)).sum(0).cpu()
            
            # Increment total image count by batch size B.
            count += xb.shape[0]
        
        # Divide accumulated sums (s) by total images (count) to get the per-channel mean activation for each relu5_x layer.
        return {lay: (s / count) for lay, s in sums.items()}
    
    # (Torch Vision Only) Store the Measured Mean in the Buffer
    def set_normalization(self, means):
        """Populate scale_{layer} buffers with 1 / mean factors for unit-mean channel scaling.

        Replicates Leon Gatys' weight-normalization scheme at inference time without mutating the underlying conv weights.
        By scaling each channel by '1 / mean(relu5_x)'
        (using the paired post-ReLU mean even for pre-ReLU conv5_x layers, since ReLU is positively homogeneous: ReLU(c * x) = c * ReLU(x) for c > 0),
        every channel enters the readout head with unit average activation while safely leaving dead channels at 1.0.

        Args:
            means (dict[str, torch.Tensor]): Per-channel activation means returned by :meth:relu_means, keyed by "relu5_1".."relu5_4" with shape (512,).
        """
        # Compute and store the 1/mean channel scaling factors for every extracted layer.
        for lay in self.layers:
            # Map 'conv5_x' to 'relu5_x' because scaling conv5_x by 1/mean(relu5_x) equals Gatys' filter rescaling. If lay is relu5_x, it stays the same.
            relu = "relu" + lay[4:] if lay.startswith("conv") else lay
            # Cast the 512-element channel mean vector to float32.
            m = means[relu].float()

            # Compute 'c=1/mean' for 512 channels (c > 1e-8) safely: Keep scale = 1.0 for dead/zero channels to avoid division by zero.
            # Clamp to 1e-8 for any tiny/zero values: Prevent NaN/inf.
            # Select (.where) element-wise across 512 channels: 1/mean if mean > 1e-8, 1 otherwise.
            scale = torch.where(m > 1e-8, 1.0 / m.clamp_min(1e-8), torch.ones_like(m))
            
            # Copy (in-place write) the computed scaling vector into the registered buffer self.scale_{lay}. Preserve the existing buffer holder.
            getattr(self, f"scale_{lay}").copy_(scale)
    
    @torch.no_grad()  # Disable gradient tracking since VGG-19 is completely frozen. Reducing GPU memory usage.
    def forward(self, x_uint8):
        """Extract, channel-normalize (multiply by scale), and concatenate multi-layer VGG-19 features for readout.

        Downstream saliency readout networks (like DeepGaze II) expect a single combined feature tensor
        where every extracted layer contributes on a uniform activation scale (unit mean per channel),
        rather than raw uncalibrated feature maps with wildly varying magnitudes across layers.

        Args:
            x_uint8 (torch.Tensor): Raw 4D RGB image batch of shape (B, H, W, 3) with dtype uint8.

        Returns:
            torch.Tensor: Concatenated, per-channel-normalized feature tensor of shape
            (B, 512 * len(self.layers), ceil(H / 16), ceil(W / 16)) (e.g., (B, 2560, H/16, W/16)).
        """
        # Convert raw (B, H, W, 3) uint8 RGB image into normalized (B, 3, H, W) input tensor.
        x = self.preprocess(x_uint8)
        # Run VGG-19 forward pass and collect the target layers (e.g., conv5_1, relu5_1, relu5_2, conv5_3, relu5_4).
        # Shape of each out layer: (B, 512, ceil(H / 16), ceil(W / 16)).
        out = self._raw(x, set(self.layers)) # Converts the tuple self.layers into a set so membership checks (if f"conv{b}_{i}" in selected_layers:) inside _raw() run in O(1) constant time.
        
        # Multiply each 512-channel layer by its per-channel normalization buffer (1.0 for gatys/official, 1/mean for torchvision).
        feats = [out[lay] * getattr(self, f"scale_{lay}").view(1, -1, 1, 1) for lay in self.layers]

        # Concatenate (Stack) all 5 normalized tensors along the channel dimension (dim=1) -> shape (B, 2560, H/16, W/16).
        # Ready for DeepGaze readout NW.
        return torch.cat(feats, dim=1)

# Factory function that wires every method in NormalizedVGG19 together from a configuration object (cfg: the vgg_source).
def build_vgg(cfg, normalization_images=None, device="cpu"):
    """Build the frozen feature network according to cfg.vgg_source.

    normalization_images: iterable of (B,H,W,3) uint8 tensors, only needed for
    'torchvision' (unless scales were saved earlier).
    """
    vgg = NormalizedVGG19(cfg.feature_layers, source=cfg.vgg_source)
    if cfg.vgg_source == "official":
        assert os.path.exists(cfg.official_weights), \
            f"{cfg.official_weights} not found: convert DeepGazeII.ckpt first (official.convert_tf_checkpoint)"
        vgg.load_official(cfg.official_weights)
    elif cfg.vgg_source == "gatys":
        path = os.path.join(cfg.raw_dir, "vgg_conv.pth")
        if not os.path.exists(path):
            os.makedirs(cfg.raw_dir, exist_ok=True)
            print("downloading normalized VGG-19 (Gatys et al.) ...")
            urllib.request.urlretrieve(cfg.gatys_weights_url, path)
        vgg.load_gatys(path)
    elif cfg.vgg_source == "torchvision":
        vgg.load_torchvision()
        scale_path = os.path.join(cfg.raw_dir, "vgg19_torchvision_relu5_means.pt")
        if os.path.exists(scale_path):
            means = torch.load(scale_path)
        else:
            assert normalization_images is not None, "need images to normalize torchvision VGG"
            vgg.to(device)
            means = vgg.relu_means(normalization_images)
            os.makedirs(cfg.raw_dir, exist_ok=True)
            torch.save(means, scale_path)
        vgg.set_normalization(means)
    elif cfg.vgg_source == "random":  # unit tests only
        torch.manual_seed(0)
        for name in CONV_NAMES:
            nn.init.kaiming_normal_(getattr(vgg, name).weight)
    else:
        raise ValueError(cfg.vgg_source)
    vgg.eval()
    return vgg.to(device)

def build_vgg(cfg, normalization_images=None, device="cpu"):
    """Instantiate, load weights into, calibrate, and place a frozen NormalizedVGG19 backbone on device.

    Decouples model architecture (NormalizedVGG19) from environment setup: handling file checks, automatic weight downloads,
    cached channel-mean calibration for 'torchvision' weights, random initialization for unit tests, eval mode, and device placement in one entry point.

    Args:
        cfg: Configuration object providing:
            feature_layers (Sequence[str]): Layer names to extract (e.g., ('conv5_1', ...)).
            vgg_source (str): Weight source ('official', 'gatys', 'torchvision', or 'random').
            official_weights (str): Path to converted TensorFlow DeepGazeII weights (.pt/.pth).
            raw_dir (str): Directory for caching downloaded weights and computed channel means.
            gatys_weights_url (str): Download URL for Gatys' normalized VGG-19 checkpoint.
        normalization_images (Iterable[torch.Tensor], optional): Iterable yielding (B, H, W, 3) uint8 RGB image batches.
            Required only when cfg.vgg_source == 'torchvision' and cached channel means do not yet exist on disk. Defaults to None.
        device (str | torch.device, optional): Target device ('cpu', 'cuda', etc.). Defaults to 'cpu'.

    Returns:
        NormalizedVGG19: Frozen feature extractor in eval() mode on the requested device.

    Raises:
        AssertionError: If 'official' weights are missing or 'torchvision' lacks calibration images.
        ValueError: If cfg.vgg_source is not one of the four supported options.
    """
    # Instantiate the VGG-19 skeleton with target layers and source-specific input normalization buffers. Register the right scale buffer.
    vgg = NormalizedVGG19(cfg.feature_layers, source=cfg.vgg_source)

    # Branch 1: Load weights extracted from the official TensorFlow DeepGaze II checkpoint.
    if cfg.vgg_source == "official":
        # Fail fast with actionable instructions if the converted TF checkpoint file does not exist.
        assert os.path.exists(cfg.official_weights), f"{cfg.official_weights} not found: convert DeepGazeII.ckpt first (official.convert_tf_checkpoint)"
        # Load the official TensorFlow-ported weights into vgg. Pre-normalised weights -> layer scale is 1.
        vgg.load_official(cfg.official_weights)

    # Branch 2: Load Leon Gatys' pre-normalized VGG-19 weights (downloading once if not cached locally).
    elif cfg.vgg_source == "gatys":
        # Build local cache path inside cfg.raw_dir.
        path = os.path.join(cfg.raw_dir, "vgg_conv.pth")
        # Lazily download the checkpoint on first run if it is not already on disk.
        if not os.path.exists(path):
            os.makedirs(cfg.raw_dir, exist_ok=True)
            print("downloading normalized VGG-19 (Gatys et al.) ...")
            urllib.request.urlretrieve(cfg.gatys_weights_url, path)
        # Load Gatys' pre-normalized weights into vgg -> layer scale is 1.
        vgg.load_gatys(path)

    # Branch 3: Load standard PyTorch torchvision weights and calibrate unit-mean channel scales.
    elif cfg.vgg_source == "torchvision":
        # Load unnormalized ImageNet weights from torchvision.
        vgg.load_torchvision()
        # The cache file for the 512-channel activation means -> avoid recomputing every run.
        scale_path = os.path.join(cfg.raw_dir, "vgg19_torchvision_relu5_means.pt")
        # Reuse precomputed channel means if already saved on disk.
        if os.path.exists(scale_path):
            means = torch.load(scale_path)
        else:
            # Ensure calibration image batches were supplied since no cached stats exist yet.
            assert normalization_images is not None, "need images to normalize torchvision VGG"
            # Move model to target device (e.g., GPU) before running the dataset calibration pass.
            vgg.to(device)
            # Compute per-channel mean activations for relu5_1..relu5_4 across normalization_images.
            means = vgg.relu_means(normalization_images)
            # Save the computed means to disk so future runs skip the calibration pass.
            os.makedirs(cfg.raw_dir, exist_ok=True)
            torch.save(means, scale_path)
        # Populate self.scale_{layer} buffers with 1 / mean factors.
        vgg.set_normalization(means)

    # Branch 4: Deterministic Kaiming-normal random weights for fast offline unit testing.
    elif cfg.vgg_source == "random":  # unit tests only
        # Fix RNG seed so unit tests produce reproducible outputs across runs.
        torch.manual_seed(0)
        # Re-initialize all 16 convolutional layer weights with Kaiming normal distribution.
        for name in CONV_NAMES:
            nn.init.kaiming_normal_(getattr(vgg, name).weight)

    # Reject unknown weight source strings explicitly.
    else:
        raise ValueError(cfg.vgg_source)

    # Switch module to evaluation mode (good practice even without Dropout/BatchNorm).
    vgg.eval()
    # Move all parameters and registered buffers to the target device and return.
    return vgg.to(device)