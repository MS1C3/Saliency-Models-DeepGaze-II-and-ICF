"""
Evaluation metrics, following Sec. 3.5 and pysaliency's conventions:

  IG   : information gain over the center bias, bits/fixation (Eq. 5)
  LL   : log-likelihood relative to a uniform model, bits/fixation
  AUC  : saliency map = predicted density; negatives = all pixels of the image
  sAUC : saliency map = density / center-bias density; negatives = fixations of
         all *other* images (rescaled to this image's size)
  NSS  : saliency map = predicted density, standardized per image
All averaged over fixations (pysaliency average='fixation').
"""
import math

import numpy as np

LOG2 = math.log(2.0)


def auc_many_positives(pos, neg_sorted):
    """AUC per positive against sorted negatives (ties count 1/2)."""
    lo = np.searchsorted(neg_sorted, pos, side="left")
    hi = np.searchsorted(neg_sorted, pos, side="right")
    return (lo + 0.5 * (hi - lo)) / len(neg_sorted)


def image_metrics(logp, log_cb, x, y, neg_x, neg_y):
    """All per-fixation metric values for one image.

    logp, log_cb : (H, W) float64 log densities (each sums to 1 in prob space)
    x, y         : fixation coordinates (float, pixels)
    neg_x, neg_y : shuffled non-fixations for sAUC (int pixel indices)
    """
    H, W = logp.shape
    ix = np.clip(np.floor(x).astype(int), 0, W - 1)
    iy = np.clip(np.floor(y).astype(int), 0, H - 1)
    lp = logp[iy, ix]
    lcb = log_cb[iy, ix]
    out = {}
    out["IG"] = (lp - lcb) / LOG2
    out["LL"] = (lp + math.log(H * W)) / LOG2
    out["LL_cb"] = (lcb + math.log(H * W)) / LOG2
    dens = np.exp(logp)
    out["AUC"] = auc_many_positives(dens[iy, ix], np.sort(dens.ravel()))
    sal = logp - log_cb  # monotone in density / center-bias density
    if len(neg_x):
        nx = np.clip(neg_x, 0, W - 1)
        ny = np.clip(neg_y, 0, H - 1)
        out["sAUC"] = auc_many_positives(sal[iy, ix], np.sort(sal[ny, nx]))
    std = dens.std()
    out["NSS"] = (dens[iy, ix] - dens.mean()) / (std if std > 0 else 1.0)
    # same metrics for the center bias alone (sanity row "Centerbias" of Fig. 3b)
    dcb = np.exp(log_cb)
    out["AUC_cb"] = auc_many_positives(dcb[iy, ix], np.sort(dcb.ravel()))
    out["NSS_cb"] = (dcb[iy, ix] - dcb.mean()) / dcb.std()
    return out


def shuffled_nonfixations(dataset, i, eval_indices):
    """Fixations of all other evaluated images, rescaled to image i (pysaliency 'shuffled')."""
    mask = dataset.fixation_mask(eval_indices) & (dataset.fix_n != i)
    n = dataset.fix_n[mask]
    H, W = dataset.full_shapes[i]
    xs = dataset.fix_x[mask] * (W / dataset.full_shapes[n, 1])
    ys = dataset.fix_y[mask] * (H / dataset.full_shapes[n, 0])
    return xs.astype(int), ys.astype(int)


class MetricAccumulator:
    def __init__(self):
        self.values = {}
        self.per_image = {}

    def add(self, image_index, metrics):
        for k, v in metrics.items():
            self.values.setdefault(k, []).append(np.asarray(v, float))
        self.per_image[int(image_index)] = {k: float(np.mean(v)) for k, v in metrics.items()}
        self.per_image[int(image_index)]["n_fix"] = int(len(metrics["IG"]))

    def summary(self, gold_ig=None):
        s = {k: float(np.mean(np.concatenate(v))) for k, v in self.values.items()}
        for k in ["AUC", "sAUC", "AUC_cb"]:
            if k in s:
                s[k] *= 100.0
        s["n_fixations"] = int(sum(len(v) for v in self.values["IG"]))
        s["n_images"] = len(self.per_image)
        if gold_ig:
            s["IGE_percent"] = 100.0 * s["IG"] / gold_ig
        return s
