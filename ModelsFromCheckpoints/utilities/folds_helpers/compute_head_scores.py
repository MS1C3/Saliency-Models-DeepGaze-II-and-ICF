"""
2nd.
Evaluate all 10 readout heads of DeepGaze II and/or ICF across the MIT1003 dataset.

Loads the converted PyTorch checkpoint(s), centerbias template(s), and cached MIT1003 dataset (datasets/MIT1003/),
computes per-image mean log-density at human fixation coordinates for each of the 10 ensemble readout heads,
and saves the resulting (10, 1003) score matrix to:
    - DeepGaze II: checkpoints/DeepGazeII/mit1003_dg2_head_scores.npy
    - ICF:         checkpoints/ICF/mit1003_icf_head_scores.npy

Supports computing scores for either model individually or both sequentially via CLI flags,
and loads the MIT1003 dataset once when running both.

Prerequisites:
    - Converted PyTorch weights (deepgaze2_official.pt and/or icf_official.pt) and
        centerbias.npy inside checkpoints/ directory.
    - Cached MIT1003 HDF5 dataset under datasets/MIT1003/ (run prepare_mit1003.py first).

Usage:
    python ModelsFromCheckpoints/utilities/folds_helpers/compute_head_scores.py                       # Computes both models
    python ModelsFromCheckpoints/utilities/folds_helpers/compute_head_scores.py --model deepgaze2     # DeepGaze II only
    python ModelsFromCheckpoints/utilities/folds_helpers/compute_head_scores.py --model icf           # ICF only
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Callable
import numpy as np

# Compatibility shim for pysaliency under NumPy 2.x (where np.string_ was removed)
if not hasattr(np, "string_"):
    np.string_ = np.bytes_

import torch
from tqdm import tqdm
import pysaliency

SCRIPT_PATH = Path(__file__).resolve()
MODELS_DIR = SCRIPT_PATH.parents[2]  # Saliency-Models-DeepGaze-II-and-ICF/ModelsFromCheckpoints
REPO_ROOT = SCRIPT_PATH.parents[3]   # Saliency-Models-DeepGaze-II-and-ICF

if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))

from official import OfficialDeepGazeII, OfficialICF, centerbias_for_image


# Registry mapping CLI model keys to their loader, checkpoint, centerbias, and output score paths
MODEL_CONFIGS: dict[str, dict] = {
    "deepgaze2": {
        "display_name": "DeepGaze II",
        "loader": lambda p: OfficialDeepGazeII.load(str(p)),
        "ckpt_path": MODELS_DIR / "checkpoints/DeepGazeII/deepgaze2_official.pt",
        "cb_path": MODELS_DIR / "checkpoints/centerbias.npy",
        "out_path": MODELS_DIR / "checkpoints/DeepGazeII/mit1003_dg2_head_scores.npy",
    },
    "icf": {
        "display_name": "ICF",
        "loader": lambda p: OfficialICF.load(str(p)),
        "ckpt_path": MODELS_DIR / "checkpoints/ICF/icf_official.pt",
        "cb_path": MODELS_DIR / "checkpoints/centerbias.npy",
        "out_path": MODELS_DIR / "checkpoints/ICF/mit1003_icf_head_scores.npy",
    },
}

def compute_scores_for_model(
    display_name: str,
    loader: Callable[[Path], torch.nn.Module],
    ckpt_path: Path,
    cb_path: Path,
    out_path: Path,
    stimuli,
    fixations,
    device: str,
) -> None:
    """Evaluate all 10 readout heads of a single model across MIT1003 and save (10, N) scores.

    Args:
        display_name: Human-readable model name for progress bar and logging.
        loader: Callable (a lambda) taking `ckpt_path` and returning a loaded PyTorch model.
        ckpt_path: Path to the converted `.pt` checkpoint.
        cb_path: Path to the `centerbias.npy` template file.
        out_path: Destination `.npy` path for the `(10, N_stimuli)` score matrix.
        stimuli: Loaded pysaliency MIT1003 stimuli object.
        fixations: Loaded pysaliency MIT1003 fixations object.
        device: Torch device string ("cuda" or "cpu").
    """
    if not ckpt_path.exists():
        print(f"[SKIP] {display_name}: checkpoint not found at {ckpt_path}")
        return

    print(f"\n=== Computing 10-head scores for {display_name} ===")
    # .to and .eval are done here to avoid repeated calls inside the loop.
    # Both come from PyTorch base class torch.nn.Module.
    # loader() instantiates the model and overwrites the 10 readout heads' conv weights/biases, sigmas (blur), and alphas (center-bias)
    # with the trained values from the converted .pt checkpoint (originally extracted from the TensorFlow .data-* shard).
    model = loader(ckpt_path).to(device) # .to recursively moves all model parameters and buffers to the specified device.
    model.eval() # Safe Guard: Set model to evaluation mode (disables dropout, batchnorm, etc.).

    # Load the 2D spatial center-bias prior template (log-density values, e.g., shape (1024, 1024))
    # that will be resized to each stimulus and added to the blurred readout logits (scaled by alpha).
    cb_template = np.load(cb_path)
    n_stimuli = len(stimuli) # Number of images.
    # Matrix S[k, i] stores mean log-density of readout head k at human fixations on image i.
    # Each entry is a single scalar (float64) representing head k's mean predicted log-density.
    # For each image, take all values on the grid, which each matches each human fixation location, and average them.
    S = np.zeros((10, n_stimuli), dtype=np.float64) # Shape: (10, 1003) for MIT1003.
    
    # no_grad() skips storing intermediate activations for backpropagation. Reducing memory usage and speeding up execution.
    with torch.no_grad():
        # Iterate over all stimuli in the dataset. i is the 0-based image index (matching fixations.n == i
        # and column i of score matrix S), and stim is a lazy-loading pysaliency Stimulus wrapper.
        for i, stim in enumerate(tqdm(stimuli, desc=f"Scoring {display_name} (10 heads)")):
            # Load the raw RGB image array of shape (H, W, 3) from disk on demand.
            img = stim.stimulus_data  # (H, W, 3) uint8 RGB array.
            # Expand grayscale stimuli to 3 identical RGB channels expected by the backbone.
            if img.ndim == 2:
                img = np.repeat(img[:, :, None], 3, axis=2) # Duplicate.
            H, W = img.shape[:2]

            # Rescale and renormalize the center-bias template to match native stimulus (H, W).
            cb = centerbias_for_image(cb_template, (H, W))

            # Convert image (H, W, 3) -> (1, 3, H, W) and log center-bias (H,W) -> (1, 1, H, W) on target device.
            img_t = torch.from_numpy(img.astype(np.float32)).permute(2, 0, 1)[None].to(device)
            cb_t = torch.from_numpy(cb.astype(np.float32))[None, None].to(device)

            # Predict log-density maps for all 10 cross-validated readout heads simultaneously.
            # Extract shared backbone features once and evaluate all 10 readout heads -> member_maps: (10, 1, H, W) = (#Heads, Batch, H, W).
            # call via the instance (model) trigger __call__(), which executes forward() (from OfficialModel).
            _, member_maps = model(img_t, cb_t, return_members=True)
            # Squeezes out the dummy channel axis and brings the 10 predicted log-density maps back to CPU as a (10, H, W) NumPy array.
            member_maps = member_maps[:, 0].cpu().numpy() # (10, H, W). (#Head, H, W).
            
            # Select all eye-fixation coordinates (y, x) recorded on stimulus i.
            img_fix = fixations[fixations.n == i]
            xs = np.clip(np.round(img_fix.x).astype(int), 0, W - 1) # Shape: (N_i,).
            ys = np.clip(np.round(img_fix.y).astype(int), 0, H - 1) # Shape: (N_i,).

            # Compute mean log-density at fixated pixels independently for each of the 10 heads.
            for k in range(10):
                S[k, i] = member_maps[k, ys, xs].mean() # A scalar.

    os.makedirs(out_path.parent, exist_ok=True)
    np.save(out_path, S)
    print(f"Saved {display_name} score matrix ({S.shape}) to {out_path}")


def parse_args() -> argparse.Namespace:
    """Parse command-line options selecting which model(s) to score."""
    parser = argparse.ArgumentParser(
        description="Compute 10-head MIT1003 log-density score matrices for DeepGaze II and/or ICF."
    )
    parser.add_argument(
        "-m",
        "--model",
        choices=["deepgaze2", "icf", "both"],
        default="both",
        help="Which model to score: 'deepgaze2', 'icf', or 'both' (default: both).",
    )
    return parser.parse_args()


def main() -> None:
    """Load MIT1003 once and compute 10-head score matrices for the requested model(s)."""
    args = parse_args()
    targets = ["deepgaze2", "icf"] if args.model == "both" else [args.model]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    dataset_dir = REPO_ROOT / "datasets"
    stimuli, fixations = pysaliency.get_mit1003(location=str(dataset_dir))

    for key in targets:
        cfg = MODEL_CONFIGS[key]
        compute_scores_for_model(
            display_name=cfg["display_name"],
            loader=cfg["loader"],
            ckpt_path=cfg["ckpt_path"],
            cb_path=cfg["cb_path"],
            out_path=cfg["out_path"],
            stimuli=stimuli,
            fixations=fixations,
            device=device,
        )


if __name__ == "__main__":
    main()
