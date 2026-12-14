"""
2nd.
Evaluate all 10 DeepGaze II readout heads across the MIT1003 dataset.

Loads the converted PyTorch DeepGaze II checkpoint, centerbias template, and cached MIT1003 dataset (datasets/MIT1003/),
computes per-image mean log-density at human fixation coordinates for each of the 10 ensemble readout heads,
and saves the resulting (10, 1003) score matrix to checkpoints/DeepGazeII/mit1003_head_scores.npy.

Prerequisites:
    - Converted PyTorch weights at checkpoints/DeepGazeII/deepgaze2_official.pt and centerbias template at checkpoints/DeepGazeII/centerbias.npy.
    - Cached MIT1003 HDF5 dataset under datasets/MIT1003/ (Note: run prepare_mit1003.py first if not yet downloaded/extracted).

Usage:
    python utilities/folds_helpers/compute_head_scores.py
"""

import os
import sys
from pathlib import Path
import numpy as np

if not hasattr(np, "string_"):
    np.string_ = np.bytes_

import torch
from tqdm import tqdm
import pysaliency

# Resolve repository root (project_root/checkers/folds_checkers/ -> parents[2])
# so local module imports and checkpoint/dataset paths work from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from official import OfficialDeepGazeII, centerbias_for_image

def main():
    """Score every MIT1003 image across all 10 DeepGaze II readout heads and save to disk.

    Workflow:
        1. Loads the converted OfficialDeepGazeII model in evaluation mode.
        2. Loads the cached MIT1003 stimuli, human fixations, and spatial center-bias prior.
        3. Runs each native-resolution stimulus through all 10 readout heads (return_members=True).
        4. Records each head's mean predicted log-density at the ground-truth fixation coordinates
           into a (10, N_stimuli) matrix S and saves it to checkpoints/DeepGazeII/mit1003_head_scores.npy.
    """

    ckpt_path = PROJECT_ROOT / "checkpoints/DeepGazeII/deepgaze2_official.pt"
    cb_path = PROJECT_ROOT / "checkpoints/DeepGazeII/centerbias.npy"
    dataset_dir = PROJECT_ROOT / "datasets"
    out_path = PROJECT_ROOT / "checkpoints/DeepGazeII/mit1003_head_scores.npy"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load model checkpoint and switch to deterministic inference mode.
    model = OfficialDeepGazeII.load(ckpt_path).to(device)
    model.eval()

    # Load cached MIT1003 stimuli, fixation records, and 1024x1024 center-bias template.
    stimuli, fixations = pysaliency.get_mit1003(location=dataset_dir)
    cb_template = np.load(cb_path)

    n_stimuli = len(stimuli)
    # Matrix S[k, i] stores mean log-density of readout head k at human fixations on image i.
    S = np.zeros((10, n_stimuli), dtype=np.float64)

    with torch.no_grad():
        for i, stim in enumerate(tqdm(stimuli, desc="Scoring all 10 heads")):
            img = stim.stimulus_data  # (H, W, 3) uint8 numpy array.
            # Expand grayscale stimuli to 3 identical RGB channels expected by VGG-19.
            if img.ndim == 2:
                img = np.repeat(img[:, :, None], 3, axis=2)

            H, W = img.shape[:2]
            # Rescale and renormalize the center-bias template to match stimulus (H, W).
            cb = centerbias_for_image(cb_template, (H, W))

            # Convert image (1, 3, H, W) and log center-bias (1, 1, H, W) to device tensors.
            img_t = torch.from_numpy(img.astype(np.float32)).permute(2, 0, 1)[None].to(device)
            cb_t = torch.from_numpy(cb.astype(np.float32))[None, None].to(device)

            # Predict log-density maps for all 10 cross-validated readout heads simultaneously.
            _, member_maps = model(img_t, cb_t, return_members=True)  # (10, 1, H, W)
            member_maps = member_maps[:, 0].cpu().numpy()             # (10, H, W)

            # Extract human fixation coordinates on image i and clamp to valid pixel bounds.
            img_fix = fixations[fixations.n == i]
            xs = np.clip(np.round(img_fix.x).astype(int), 0, W - 1)
            ys = np.clip(np.round(img_fix.y).astype(int), 0, H - 1)

            # Compute mean log-density at fixated pixels independently for each of the 10 heads.
            for k in range(10):
                S[k, i] = member_maps[k, ys, xs].mean()

    # Persist the (10, 1003) score matrix for downstream fold-split verification.
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, S)
    print(f"Saved score matrix to {out_path}")


if __name__ == "__main__":
    main()