"""
The OFFICIAL DeepGaze II (Kümmerer et al.), ported 1:1 from the authors' TensorFlow
checkpoint (DeepGazeII.ckpt) to PyTorch.

Architecture as read from the TensorFlow graph (not from the paper text):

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

Usage:
    convert_tf_checkpoint('DeepGazeII.ckpt', 'deepgaze2_official.pt')   # once, needs tensorflow
    model = OfficialDeepGazeII.load('deepgaze2_official.pt').to('cuda')
    cb = centerbias_for_image('centerbias.npy', image.shape[:2])
    log_density = model.predict(image, cb)                              # (H, W) numpy
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VGG_BLOCKS = [2, 2, 4, 4, 4]
VGG_CHANNELS = [64, 128, 256, 512, 512]
FEATURE_LAYERS = ["conv5_1", "relu5_1", "relu5_2", "conv5_3", "relu5_4"]
BGR_MEAN = (103.94000244140625, 116.77999877929688, 123.68000030517578)


def convert_tf_checkpoint(ckpt_prefix, out_path):
    """Read DeepGazeII.ckpt (.index + .data-*) and save a PyTorch state dict."""
    import tensorflow as tf
    r = tf.train.load_checkpoint(ckpt_prefix)
    sd = {}
    for b, n in enumerate(VGG_BLOCKS, start=1):
        for i in range(1, n + 1):
            w = r.get_tensor(f"features1/conv{b}/conv{b}_{i}/weights")      # HWIO
            sd[f"vgg.conv{b}_{i}.weight"] = torch.from_numpy(w.transpose(3, 2, 0, 1).copy())
            sd[f"vgg.conv{b}_{i}.bias"] = torch.from_numpy(r.get_tensor(f"features1/conv{b}/conv{b}_{i}/biases"))
    k = 0
    while r.has_tensor(f"readout_network_{k}/conv2/weights"):
        p = f"readout_network_{k}"
        w1 = np.concatenate([r.get_tensor(f"{p}/conv1_part{j}/weights") for j in range(5)], axis=2)
        sd[f"readouts.{k}.conv1.weight"] = torch.from_numpy(w1.transpose(3, 2, 0, 1).copy())
        sd[f"readouts.{k}.conv1.bias"] = torch.from_numpy(r.get_tensor(f"{p}/conv1/biases"))
        for c in (2, 3):
            sd[f"readouts.{k}.conv{c}.weight"] = torch.from_numpy(r.get_tensor(f"{p}/conv{c}/weights").transpose(3, 2, 0, 1).copy())
            sd[f"readouts.{k}.conv{c}.bias"] = torch.from_numpy(r.get_tensor(f"{p}/conv{c}/biases"))
        sd[f"readouts.{k}.conv4.weight"] = torch.from_numpy(r.get_tensor(f"{p}/conv4/weights").transpose(3, 2, 0, 1).copy())
        sd[f"readouts.{k}.alpha"] = torch.tensor(float(r.get_tensor(f"saliency_map_{k}/alpha")))
        sd[f"readouts.{k}.sigma"] = torch.tensor(float(r.get_tensor(f"saliency_map_{k}/sigma")))
        k += 1
    torch.save({"state_dict": sd, "n_readouts": k}, out_path)
    return out_path


def _same_pads(n, k):
    out = math.ceil(n / k)
    total = max((out - 1) * k + k - n, 0)
    return total // 2, total - total // 2   # TF puts the smaller half before


def tf_avg_pool_same(x, k):
    """TF AvgPool, kernel=stride=k, padding SAME: padding split before/after like TF and
    not counted in the mean."""
    pt, pb = _same_pads(x.shape[-2], k)
    pl, pr = _same_pads(x.shape[-1], k)
    ones = torch.ones_like(x[:, :1])
    s = F.avg_pool2d(F.pad(x, (pl, pr, pt, pb)), k, k)
    c = F.avg_pool2d(F.pad(ones, (pl, pr, pt, pb)), k, k)
    return s / c


class VGG19(nn.Module):
    def __init__(self):
        super().__init__()
        cin = 3
        for b, n in enumerate(VGG_BLOCKS, start=1):
            for i in range(1, n + 1):
                setattr(self, f"conv{b}_{i}", nn.Conv2d(cin, VGG_CHANNELS[b - 1], 3, padding=1))
                cin = VGG_CHANNELS[b - 1]

    def forward(self, x):
        out = {}
        for b, n in enumerate(VGG_BLOCKS, start=1):
            for i in range(1, n + 1):
                x = getattr(self, f"conv{b}_{i}")(x)
                out[f"conv{b}_{i}"] = x
                x = F.relu(x)
                out[f"relu{b}_{i}"] = x
            if b == 5:
                break
            x = F.max_pool2d(x, 2, 2, ceil_mode=True)  # TF SAME max pooling
        return [out[l] for l in FEATURE_LAYERS]


class OfficialReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(2560, 16, 1)
        self.conv2 = nn.Conv2d(16, 32, 1)
        self.conv3 = nn.Conv2d(32, 2, 1)
        self.conv4 = nn.Conv2d(2, 1, 1, bias=False)
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.sigma = nn.Parameter(torch.tensor(5.0))

    def saliency(self, upsampled_features):
        x = F.relu(self.conv1(upsampled_features))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.conv4(x)
        return blur41(x, self.sigma)


def blur41(x, sigma, taps=41):
    r = taps // 2
    t = torch.arange(taps, device=x.device, dtype=x.dtype) - r
    k = torch.exp(-(t ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    x = F.pad(x, (0, 0, r, r), mode="replicate")
    x = F.conv2d(x, k.view(1, 1, -1, 1))
    x = F.pad(x, (r, r, 0, 0), mode="replicate")
    return F.conv2d(x, k.view(1, 1, 1, -1))


def _log_normalize(x):
    return x - torch.logsumexp(x.flatten(1), 1).view(-1, 1, 1, 1)


class OfficialDeepGazeII(nn.Module):
    def __init__(self, n_readouts=10):
        super().__init__()
        self.vgg = VGG19()
        self.readouts = nn.ModuleList([OfficialReadout() for _ in range(n_readouts)])
        self.register_buffer("bgr_mean", torch.tensor(BGR_MEAN).view(1, 3, 1, 1), persistent=False)
        for p in self.parameters():
            p.requires_grad_(False)

    @classmethod
    def load(cls, path):
        d = torch.load(path, map_location="cpu")
        m = cls(d["n_readouts"])
        m.load_state_dict(d["state_dict"])
        return m.eval()

    def features(self, image):
        """image: (B,3,H,W) float RGB 0..255 -> 2560-ch features on the 1/4 grid (upsampled, cropped)."""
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

    @torch.no_grad()
    def forward(self, image, log_centerbias, members=None, return_members=False):
        """image (B,3,H,W) RGB 0..255; log_centerbias (B,1,H,W) -> log density (B,H,W)."""
        H, W = image.shape[-2:]
        feats = self.features(image)
        cb4 = tf_avg_pool_same(log_centerbias, 4)
        members = range(len(self.readouts)) if members is None else members
        outs = []
        for k in members:
            ro = self.readouts[k]
            s = ro.saliency(feats) + ro.alpha * cb4
            s = _log_normalize(s)
            s = s.repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)[:, :, :H, :W]
            outs.append(_log_normalize(s)[:, 0])
        outs = torch.stack(outs)
        ens = torch.logsumexp(outs, 0) - math.log(len(outs))
        return (ens, outs) if return_members else ens

    @torch.no_grad()
    def predict(self, image_rgb_uint8, log_centerbias):
        dev = self.bgr_mean.device
        img = torch.from_numpy(np.asarray(image_rgb_uint8, np.float32)).permute(2, 0, 1)[None].to(dev)
        cb = torch.from_numpy(np.asarray(log_centerbias, np.float32))[None, None].to(dev)
        return self(img, cb)[0].double().cpu().numpy()


def centerbias_for_image(template, shape):
    """Official recipe: nearest-neighbour rescale of the 1024x1024 template, renormalized."""
    from scipy.ndimage import zoom
    from scipy.special import logsumexp
    if isinstance(template, str):
        template = np.load(template)
    H, W = shape
    cb = zoom(template, (H / template.shape[0], W / template.shape[1]), order=0, mode="nearest")
    return cb - logsumexp(cb)


def run_tf_model(ckpt_prefix, images, log_centerbiases):
    """Run a released TensorFlow model (DeepGazeII.ckpt or ICF.ckpt) as the authors intended.
    images: list of (H,W,3) RGB arrays; log_centerbiases: list of (H,W). Returns list of (H,W)."""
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
                r = sess.run(ld, {inp: np.asarray(img, np.float32)[None],
                                  cbt: np.asarray(cb, np.float32)[None, :, :, None]})
                out.append(r[0, :, :, 0].astype(np.float64))
    return out


def collect_official_files(src_dir, dst_dir):
    """Copy uploaded checkpoint files (whatever Drive/browser renamed them to) into dst_dir
    with the names TensorFlow expects: <name>.ckpt.index / .data-00000-of-00001 / .meta."""
    import glob, os, re, shutil
    os.makedirs(dst_dir, exist_ok=True)
    found = {}
    for f in glob.glob(os.path.join(src_dir, "*")):
        b = os.path.basename(f)
        name = "DeepGazeII" if "deepgaze" in b.lower() else ("ICF" if "icf" in b.lower() else None)
        if "centerbias" in b.lower() and b.endswith(".npy"):
            shutil.copy(f, os.path.join(dst_dir, "centerbias.npy")); found["centerbias"] = True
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
        print(f"{name}: {'complete' if len(have) == 3 else 'MISSING ' + str(set(['index','meta','data-00000-of-00001']) - set(have))}")
    print("centerbias.npy:", "ok" if "centerbias" in found else "MISSING")
    return dst_dir
