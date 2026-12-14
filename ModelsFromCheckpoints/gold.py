"""
Gold standard (Sec. 3.5): predict one subject's fixations on an image from the
fixations of all *other* subjects on that image (leave-one-subject-out), with a
Gaussian KDE. Regularized by mixing with the center bias. Bandwidth and mixing
weight are chosen on a random subset of images. Needed only for "information
gain explained" (Eq. 6); optional.
"""
import math

import numpy as np
import torch

from centerbias import blur_zero_pad

LOG2 = math.log(2.0)


def gold_loglik_per_fixation(dataset, i, log_cb, sigmas, weights, device="cpu"):
    """Returns array (len(sigmas), len(weights), n_fix) of log2 p_gold at the fixations."""
    x, y, subj = dataset.fixations(i)
    H, W = dataset.full_shapes[i]
    ix = np.clip(np.floor(x).astype(int), 0, W - 1)
    iy = np.clip(np.floor(y).astype(int), 0, H - 1)
    subjects = np.unique(subj)
    out = np.full((len(sigmas), len(weights), len(x)), np.nan)
    if len(subjects) < 2:
        return out
    hists = torch.zeros(len(subjects), H * W, dtype=torch.float32, device=device)
    for k, s in enumerate(subjects):
        m = subj == s
        hists[k].index_add_(0, torch.from_numpy(iy[m] * W + ix[m]).to(device),
                            torch.ones(int(m.sum()), device=device))
    hists = hists.view(-1, H, W)
    others = hists.sum(0, keepdim=True) - hists
    cb = torch.exp(log_cb.to(device).double())
    for a, sig in enumerate(sigmas):
        kde = blur_zero_pad(others.double(), sig, sig)
        kde = kde / kde.sum(dim=(1, 2), keepdim=True).clamp_min(1e-300)
        for k, s in enumerate(subjects):
            m = np.where(subj == s)[0]
            vals_kde = kde[k][torch.from_numpy(iy[m]).to(device), torch.from_numpy(ix[m]).to(device)]
            vals_cb = cb[torch.from_numpy(iy[m]).to(device), torch.from_numpy(ix[m]).to(device)]
            for b, w in enumerate(weights):
                p = (1 - w) * vals_kde + w * vals_cb
                out[a, b, m] = (torch.log(p) / LOG2).cpu().numpy()
    return out
