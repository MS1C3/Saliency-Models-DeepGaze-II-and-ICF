"""
Center bias p_baseline (Sec. 3.1, Eq. 2): Gaussian kernel density estimate over
fixations, in normalized image coordinates (u = x/W, v = y/H), mixed with a small
uniform component, evaluated on the pixel grid of every image shape.

The KDE is fitted ONLY on the fixations it is given. Callers pass the training
images of a fold; nothing else ever enters (see pipeline.py / leakage.py).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F


def _gauss1d(sigma, device):
    r = max(1, int(math.ceil(4 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float64)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def blur_zero_pad(img, sigma_y, sigma_x):
    """Separable Gaussian blur with zero padding; img: (B, H, W) float64 tensor.
    Done with FFTs: same result as conv2d (checked to ~1e-14) but without the huge memory use of
    float64 conv2d with wide kernels (that crashed on 1920x1080 images)."""
    ky = _gauss1d(sigma_y, img.device)
    kx = _gauss1d(sigma_x, img.device)

    def along(x, k, dim):
        n = x.shape[dim]
        r = len(k) // 2
        L = n + 2 * r  # long enough that nothing wraps around = zero padding
        shape = [1] * x.dim()
        shape[dim] = -1
        y = torch.fft.irfft(torch.fft.rfft(x, n=L, dim=dim) * torch.fft.rfft(k, n=L).view(shape), n=L, dim=dim)
        return y.narrow(dim, r, n)

    return along(along(img, ky, 1), kx, 2)


def histogram(u, v, shape, device="cpu"):
    H, W = shape
    ix = np.clip(np.floor(np.asarray(u) * W).astype(np.int64), 0, W - 1)
    iy = np.clip(np.floor(np.asarray(v) * H).astype(np.int64), 0, H - 1)
    h = np.bincount(iy * W + ix, minlength=H * W).astype(np.float64).reshape(H, W)
    return torch.from_numpy(h).to(device)


def log_density_from_hist(hist, bandwidth, eps):
    """hist: (H, W) or (B, H, W) counts -> log density (same shape), sums to 1 per image."""
    squeeze = hist.dim() == 2
    if squeeze:
        hist = hist[None]
    H, W = hist.shape[-2:]
    kde = blur_zero_pad(hist.double(), bandwidth * H, bandwidth * W)
    kde = kde / kde.sum(dim=(1, 2), keepdim=True).clamp_min(1e-300)
    p = (1 - eps) * kde + eps / (H * W)
    out = torch.log(p)
    return out[0] if squeeze else out


class CenterBias:
    """KDE center bias fitted on a given set of (normalized) fixations."""

    def __init__(self, u, v, bandwidth, eps, device="cpu"):
        self.u = np.asarray(u)
        self.v = np.asarray(v)
        self.bandwidth = float(bandwidth)
        self.eps = float(eps)
        self.device = device
        self._cache = {}
        self.n_fixations = len(self.u)

    def log_density(self, shape):
        """(H, W) float32 tensor on self.device."""
        shape = tuple(int(s) for s in shape)
        if shape not in self._cache:
            hist = histogram(self.u, self.v, shape, self.device)
            self._cache[shape] = log_density_from_hist(hist, self.bandwidth, self.eps).float()
        return self._cache[shape]

    def log_density_leave_one_image_out(self, shape, u_own, v_own):
        """KDE from all fixations except the given ones (the image in question).
        Only used for the PAPER-EXACT pre-training stopping criterion."""
        shape = tuple(int(s) for s in shape)
        key = ("hist", shape)
        if key not in self._cache:
            self._cache[key] = histogram(self.u, self.v, shape, self.device)
        hist = self._cache[key] - histogram(u_own, v_own, shape, self.device)
        return log_density_from_hist(hist, self.bandwidth, self.eps).float()

    def state(self):
        return {"bandwidth": self.bandwidth, "eps": self.eps, "n_fixations": self.n_fixations}


def fit_center_bias(dataset, image_indices, bandwidths, epsilons, n_cv=5, seed=0, device="cpu",
                    downscale=4, verbose=True):
    """Choose bandwidth/eps by image-wise cross-validation INSIDE image_indices, then
    fit on all fixations of image_indices. Returns a CenterBias."""
    image_indices = np.asarray(image_indices)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(image_indices)
    parts = np.array_split(perm, n_cv)
    u_all, v_all, n_all = dataset.normalized_fixations(image_indices)
    shapes = sorted({tuple(s) for s in dataset.full_shapes[image_indices]})
    small = {s: (max(8, s[0] // downscale), max(8, s[1] // downscale)) for s in shapes}

    scores = np.zeros((len(bandwidths), len(epsilons)))
    for k in range(n_cv):
        held = np.isin(n_all, parts[k])
        tr = ~held
        for bi, bw in enumerate(bandwidths):
            logps = {}
            for s in shapes:
                hist = histogram(u_all[tr], v_all[tr], small[s], device)
                Hs, Ws = small[s]
                kde = blur_zero_pad(hist[None].double(), bw * Hs, bw * Ws)[0]
                kde = kde / kde.sum()
                logps[s] = kde
            for ei, eps in enumerate(epsilons):
                ll = 0.0
                for s in shapes:
                    sel = held & np.all(dataset.full_shapes[n_all] == np.asarray(s), axis=1)
                    if not sel.any():
                        continue
                    Hs, Ws = small[s]
                    p = (1 - eps) * logps[s] + eps / (Hs * Ws)
                    ix = np.clip(np.floor(u_all[sel] * Ws).astype(int), 0, Ws - 1)
                    iy = np.clip(np.floor(v_all[sel] * Hs).astype(int), 0, Hs - 1)
                    ll += torch.log(p[iy, ix]).sum().item()
                scores[bi, ei] += ll
    bi, ei = np.unravel_index(np.argmax(scores), scores.shape)
    bw, eps = bandwidths[bi], epsilons[ei]
    if verbose:
        print(f"center bias: bandwidth={bw}, eps={eps} (CV over {len(image_indices)} images, "
              f"{len(u_all)} fixations)")
        if bi in (0, len(bandwidths) - 1) or ei in (0, len(epsilons) - 1):
            print("  note: optimum on the edge of the search grid")
    return CenterBias(u_all, v_all, bw, eps, device=device)
