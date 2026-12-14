"""
Leak-free evaluation of DeepGaze II and/or ICF on MIT1003 using their 10 cross-validated heads.

Protocol (Kümmerer et al., 2017, Sec. 3.1 & 3.5):
1. Fits (or loads cached) 10 fold-specific CenterBias KDEs via centerbias.py,
   using ONLY the 9 training folds for each head k (preventing any held-out
   fixation leakage into the center-bias prior or baseline).
2. Routes each native-resolution stimulus i strictly to the single readout
   head k whose held-out fold contains i (verified split in splits.py).
3. Computes IG, LL, AUC, sAUC, and NSS via metrics.py in a single forward pass.
4. Evaluates (and caches) the leave-one-subject-out inter-observer gold standard via gold.py
   to compute Explainable Information Gain (IGE %).
5. Saves aggregate metrics, per-image scores, and a readable summary report to results/metrics/.

Prerequisites:
- Converted PyTorch weights at checkpoints/DeepGazeII/deepgaze2_official.pt and/or checkpoints/ICF/icf_official.pt.
- Cached MIT1003 HDF5 dataset under datasets/MIT1003/.

Usage:
    python eval_mit1003.py                       # Evaluates both DeepGaze II and ICF
    python eval_mit1003.py --model deepgaze2     # Evaluates DeepGaze II only
    python eval_mit1003.py --model icf           # Evaluates ICF only
"""

import argparse
import json
import os
from typing import Callable
import numpy as np

# Compatibility shim for pysaliency under NumPy 2.x (where np.string_ was removed).
if not hasattr(np, "string_"):
    np.string_ = np.bytes_

import torch
from tqdm import tqdm
import pysaliency

from official import OfficialDeepGazeII, OfficialICF
from utilities.folds_helpers.splits import get_mit1003_splits, MODEL_SPLIT_SEEDS
from metrics import image_metrics, MetricAccumulator
from gold import gold_loglik_per_fixation, LOG2
from centerbias import fit_center_bias, CenterBias

MODEL_CONFIGS: dict[str, dict] = {
    "deepgaze2": {
        "display_name": "DeepGaze II",
        "loader": OfficialDeepGazeII.load,
        "ckpt_path": "checkpoints/DeepGazeII/deepgaze2_official.pt",
        "eval_json": "mit1003_dg2_eval.json",
        "summary_txt": "mit1003_dg2_summary.txt",
    },
    "icf": {
        "display_name": "ICF",
        "loader": OfficialICF.load,
        "ckpt_path": "checkpoints/ICF/icf_official.pt",
        "eval_json": "mit1003_icf_eval.json",
        "summary_txt": "mit1003_icf_summary.txt",
    },
}

class PysaliencyDatasetAdapter:
    """Adapts pysaliency (stimuli, fixations) to the interface expected by gold.py and centerbias.py."""

    def __init__(self, stimuli, fixations):
        """Precompute stimulus shapes and convert fixation attributes to NumPy arrays.

        Args:
            stimuli: Sequence of pysaliency stimulus objects with .stimulus_data.
            fixations: Pysaliency fixations object containing .n, .x, .y, and .subjects.
        """
        # Store (H, W) spatial dimensions for every stimulus in the dataset.
        self.full_shapes = np.array([s.stimulus_data.shape[:2] for s in stimuli])
        self.fix_n = np.asarray(fixations.n)            # Image index per fixation
        self.fix_x = np.asarray(fixations.x)            # Horizontal pixel coordinate
        self.fix_y = np.asarray(fixations.y)            # Vertical pixel coordinate
        self.fix_subj = np.asarray(fixations.subjects)  # Observer ID per fixation

    def fixations(self, i):
        """Return raw pixel coordinates `(x, y)` and `subjects` for all fixations on image `i`.

        Args:
            i: Zero-based stimulus index (`0 <= i < len(stimuli)`).

        Returns:
            Tuple `(x, y, subjects)` of 1D NumPy arrays for image `i`.
        """
        m = self.fix_n == i
        return self.fix_x[m], self.fix_y[m], self.fix_subj[m]

    def normalized_fixations(self, image_indices):
        """Return aspect-invariant normalized coordinates (u, v) and image indices for image_indices.

        Args:
            image_indices: 1D array/collection of stimulus indices to include.

        Returns:
            Tuple (u, v, n) where u = x / W in [0, 1], v = y / H in [0, 1],
            and n is the corresponding stimulus index per fixation.
        """
        m = np.isin(self.fix_n, image_indices)
        n = self.fix_n[m]
        u = self.fix_x[m] / self.full_shapes[n, 1]
        v = self.fix_y[m] / self.full_shapes[n, 0]
        return u, v, n

def get_or_fit_fold_centerbiases(
    adapter: PysaliencyDatasetAdapter,
    chunks: list[list[int]],
    n_stimuli: int,
    metrics_dir: str,
    split_seed: int | None,
    device: str,
) -> list[CenterBias]:
    """Load or fit 10 leak-free fold-specific CenterBias KDEs (trained on the other 9 folds)."""
    os.makedirs(metrics_dir, exist_ok=True)
    seed_suffix = f"seed{split_seed}" if split_seed is not None else "seq"
    # Keep legacy filename when seed == 42 so existing cached KDEs are reused automatically.
    cb_filename = (
        "mit1003_fold_cb_params.json"
        if split_seed == 42
        else f"mit1003_fold_cb_params_{seed_suffix}.json"
    )
    cb_cache_path = os.path.join(metrics_dir, cb_filename)
    all_indices = np.arange(n_stimuli)

    if os.path.exists(cb_cache_path):
        with open(cb_cache_path, "r", encoding="utf-8") as f:
            cb_params = json.load(f)
        fold_cb_models = []
        for k in range(10):
            train_indices = np.setdiff1d(all_indices, chunks[k])
            u_tr, v_tr, _ = adapter.normalized_fixations(train_indices)
            fold_cb_models.append(
                CenterBias(u_tr, v_tr, cb_params[k]["bandwidth"], cb_params[k]["eps"], device=device)
            )
        print(f"Loaded cached fold-specific CenterBias parameters ({cb_filename}).")
        return fold_cb_models

    print(f"Fitting fold-specific CenterBias KDEs ({seed_suffix}, Sec. 3.1, Eq. 2)...")
    bandwidths = np.linspace(0.01, 0.12, 12)
    epsilons = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
    fold_cb_models = []
    for k in tqdm(range(10), desc="Fitting fold CenterBias KDEs"):
        train_indices = np.setdiff1d(all_indices, chunks[k])
        cb_k = fit_center_bias(
            adapter,
            train_indices,
            bandwidths=bandwidths,
            epsilons=epsilons,
            device=device,
            verbose=(k == 0),
        )
        fold_cb_models.append(cb_k)

    with open(cb_cache_path, "w", encoding="utf-8") as f:
        json.dump([cb.state() for cb in fold_cb_models], f, indent=2)

    return fold_cb_models

def compute_mit1003_gold_ig(
    stimuli,
    fixations,
    fold_cb_models: list[CenterBias],
    head_for_image: dict[int, int],
    device: str = "cuda",
    sigmas: tuple[float, ...] = (10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 50.0),
    weights: tuple[float, ...] = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3),
    calib_size: int = 100,
    seed: int = 42,
) -> float:
    """Calibrate (sigma, weight) and compute inter-observer gold-standard IG (bits/fix) on MIT1003.

    Uses each image's held-out fold CenterBias model (fold_cb_models[head_for_image[i]])
    so both the regularization prior and baseline remain strictly out-of-sample.

    Args:
        stimuli: Pysaliency stimuli collection for MIT1003.
        fixations: Pysaliency fixations collection for MIT1003.
        fold_cb_models: List of 10 fold-specific CenterBias models (k = 0..9).
        head_for_image: Mapping from image index i to its held-out fold k.
        device: Torch device ("cuda" or "cpu") for KDE evaluation.
        sigmas: Candidate Gaussian kernel bandwidths (in pixels) for gold-standard KDE.
        weights: Candidate uniform/center-bias mixing weights for gold-standard KDE.
        calib_size: Number of random stimuli used to select (best_sigma, best_weight).
        seed: Random seed for reproducible calibration subset sampling.

    Returns:
        Dataset-wide fixation-averaged gold-standard Information Gain in bits/fixation.
    """
    adapter = PysaliencyDatasetAdapter(stimuli, fixations)
    n_stimuli = len(stimuli)

    # 1. Select optimal KDE bandwidth (sigma) and center-bias mixing weight on a random subset.
    rng = np.random.RandomState(seed)
    calib_indices = rng.choice(n_stimuli, size=min(calib_size, n_stimuli), replace=False)

    calib_ll = []
    for i in tqdm(calib_indices, desc="Calibrating gold KDE (sigma, weight)"):
        H, W = adapter.full_shapes[i]
        k = head_for_image[int(i)]
        log_cb = fold_cb_models[k].log_density((H, W))
        ll_grid = gold_loglik_per_fixation(adapter, int(i), log_cb, sigmas, weights, device=device)
        calib_ll.append(ll_grid)  # Shape: (n_sigmas, n_weights, n_fix_i)

    # Average log2-likelihood across all fixations in the calibration subset and pick best pair.
    mean_calib_ll = np.nanmean(np.concatenate(calib_ll, axis=2), axis=2)  # (n_sigmas, n_weights)
    best_a, best_b = np.unravel_index(np.nanargmax(mean_calib_ll), mean_calib_ll.shape)
    best_sigma = sigmas[best_a]
    best_weight = weights[best_b]
    print(f"Selected gold KDE hyperparameters: sigma={best_sigma}px, cb_weight={best_weight}")

    # 2. Evaluate gold IG = E[log2 p_gold(x, y) - log2 p_cb(x, y)] across all 1,003 images.
    gold_igs = []
    for i in tqdm(range(n_stimuli), desc="Evaluating gold standard IG"):
        H, W = adapter.full_shapes[i]
        k = head_for_image[i]
        log_cb_t = fold_cb_models[k].log_density((H, W))
        log_cb_np = log_cb_t.cpu().numpy().astype(np.float64)

        # Leave-one-subject-out KDE log2-density at human fixations.
        ll_gold = gold_loglik_per_fixation(
            adapter, i, log_cb_t, [best_sigma], [best_weight], device=device
        )[0, 0]  # (n_fix_i,) in log2 units

        # Center-bias log2-density at the exact same fixations.
        x, y, _ = adapter.fixations(i)
        ix = np.clip(np.floor(x).astype(int), 0, W - 1)
        iy = np.clip(np.floor(y).astype(int), 0, H - 1)
        ll_cb = log_cb_np[iy, ix] / LOG2  # Convert natural log to log2.

        gold_igs.append(ll_gold - ll_cb)
    
    gold_ig = float(np.nanmean(np.concatenate(gold_igs)))
    return gold_ig

def get_or_compute_gold_ig(
    stimuli,
    fixations,
    fold_cb_models: list[CenterBias],
    head_for_image: dict[int, int],
    metrics_dir: str,
    split_seed: int | None,
    device: str,
) -> float:
    """Load cached gold-standard IG for a given fold split or compute and cache it."""
    os.makedirs(metrics_dir, exist_ok=True)
    seed_suffix = f"seed{split_seed}" if split_seed is not None else "seq"
    gold_filename = (
        "mit1003_gold_foldcb.json"
        if split_seed == 42
        else f"mit1003_gold_foldcb_{seed_suffix}.json"
    )
    gold_cache_path = os.path.join(metrics_dir, gold_filename)

    if os.path.exists(gold_cache_path):
        with open(gold_cache_path, "r", encoding="utf-8") as f:
            gold_data = json.load(f)
        gold_ig = float(gold_data["gold_ig"])
        print(f"Loaded cached gold-standard IG ({gold_filename}): {gold_ig:.4f} bits/fix")
        return gold_ig

    gold_ig = compute_mit1003_gold_ig(
        stimuli, fixations, fold_cb_models, head_for_image, device=device
    )
    with open(gold_cache_path, "w", encoding="utf-8") as f:
        json.dump({"gold_ig": gold_ig}, f, indent=2)
    return gold_ig

def evaluate_model(
    model_key: str,
    display_name: str,
    loader: Callable[[str], torch.nn.Module],
    ckpt_path: str,
    eval_json_name: str,
    summary_txt_name: str,
    stimuli,
    fixations,
    adapter: PysaliencyDatasetAdapter,
    metrics_dir: str,
    results_dir: str,
    device: str,
) -> dict | None:
    """Run leak-free 10-fold MIT1003 evaluation for a single model and save JSON + text reports."""
    if not os.path.exists(ckpt_path):
        print(f"[SKIP] {display_name}: checkpoint not found at {ckpt_path}")
        return None

    print(f"\n=== Evaluating {display_name} on MIT1003 ===")
    n_stimuli = len(stimuli)
    split_seed = MODEL_SPLIT_SEEDS[model_key]
    chunks, head_for_image = get_mit1003_splits(n_stimuli, model=model_key)

    fold_cb_models = get_or_fit_fold_centerbiases(adapter, chunks, n_stimuli, metrics_dir, split_seed, device)

    model = loader(ckpt_path).to(device)
    model.eval()

    shapes = adapter.full_shapes
    fix_n = adapter.fix_n
    fix_x = adapter.fix_x
    fix_y = adapter.fix_y

    acc = MetricAccumulator()

    with torch.no_grad():
        for i, stim in enumerate(tqdm(stimuli, desc=f"Evaluating {display_name} (MIT1003)")):
            img = stim.stimulus_data
            if img.ndim == 2:
                img = np.repeat(img[:, :, None], 3, axis=2)

            H, W = img.shape[:2]
            k = head_for_image[i]

            log_cb_t = fold_cb_models[k].log_density((H, W))
            log_cb = log_cb_t.cpu().numpy().astype(np.float64)

            img_t = torch.from_numpy(img.astype(np.float32)).permute(2, 0, 1)[None].to(device)
            cb_t = log_cb_t[None, None]

            # Evaluate only the strictly held-out head k (members=[k] avoids running the other 9 heads).
            _, member_maps = model(img_t, cb_t, members=[k], return_members=True)
            logp = member_maps[0, 0].cpu().numpy().astype(np.float64)

            pos_mask = fix_n == i
            x = fix_x[pos_mask]
            y = fix_y[pos_mask]

            neg_mask = ~pos_mask
            other_n = fix_n[neg_mask]
            neg_x = (fix_x[neg_mask] * (W / shapes[other_n, 1])).astype(int)
            neg_y = (fix_y[neg_mask] * (H / shapes[other_n, 0])).astype(int)

            m = image_metrics(logp, log_cb, x, y, neg_x, neg_y)
            acc.add(i, m)

    gold_ig = get_or_compute_gold_ig(stimuli, fixations, fold_cb_models, head_for_image, metrics_dir, split_seed, device)

    summary = acc.summary(gold_ig=gold_ig)
    summary["gold_ig"] = gold_ig
    summary["model"] = display_name
    summary["split_seed"] = split_seed

    out_path = os.path.join(results_dir, eval_json_name)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_image": acc.per_image}, f, indent=2)

    report = "\n".join([
        f"=== {display_name} on MIT1003 (10-Fold Held-Out Evaluation, Fold-Specific CenterBias) ===",
        f"Images evaluated : {summary['n_images']} ({summary['n_fixations']} fixations)",
        f"IG   (bits/fix)  : {summary['IG']:.4f}  (Gold IG: {gold_ig:.4f})",
        f"IGE  (%)         : {summary['IGE_percent']:.2f}%",
        f"LL   (bits/fix)  : {summary['LL']:.4f}  (Centerbias: {summary['LL_cb']:.4f})",
        f"AUC  (%)         : {summary['AUC']:.2f}%  (Centerbias: {summary['AUC_cb']:.2f}%)",
        f"sAUC (%)         : {summary['sAUC']:.2f}%",
        f"NSS              : {summary['NSS']:.4f}  (Centerbias: {summary['NSS_cb']:.4f})",
    ])

    summary_txt_path = os.path.join(results_dir, summary_txt_name)
    with open(summary_txt_path, "w", encoding="utf-8") as f:
        f.write(report + "\n")

    print("\n" + report)
    print(f"\nSaved JSON metrics to {out_path}")
    print(f"Saved text summary to {summary_txt_path}")
    return summary


def parse_args() -> argparse.Namespace:
    """Parse command-line options selecting which model(s) to evaluate."""
    parser = argparse.ArgumentParser(
        description="Run leak-free 10-fold MIT1003 evaluation for DeepGaze II and/or ICF."
    )
    parser.add_argument(
        "-m",
        "--model",
        choices=["deepgaze2", "icf", "both"],
        default="both",
        help="Which model to evaluate: 'deepgaze2', 'icf', or 'both' (default: both).",
    )
    return parser.parse_args()


def main() -> None:
    """Load MIT1003 once and run leak-free 10-fold evaluation for the requested model(s)."""
    args = parse_args()
    targets = ["deepgaze2", "icf"] if args.model == "both" else [args.model]

    dataset_dir = "datasets"
    metrics_dir = "checkpoints/metrics"
    results_dir = "results"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    stimuli, fixations = pysaliency.get_mit1003(location=dataset_dir)
    adapter = PysaliencyDatasetAdapter(stimuli, fixations)

    summaries = {}
    for key in targets:
        cfg = MODEL_CONFIGS[key]
        res = evaluate_model(
            model_key=key,
            display_name=cfg["display_name"],
            loader=cfg["loader"],
            ckpt_path=cfg["ckpt_path"],
            eval_json_name=cfg["eval_json"],
            summary_txt_name=cfg["summary_txt"],
            stimuli=stimuli,
            fixations=fixations,
            adapter=adapter,
            metrics_dir=metrics_dir,
            results_dir=results_dir,
            device=device,
        )
        if res is not None:
            summaries[key] = res

    if len(summaries) == 2:
        dg2, icf = summaries["deepgaze2"], summaries["icf"]
        print("\n=== Side-by-Side Comparison (MIT1003 10-Fold Held-Out) ===")
        print(f"{'Metric':<16} | {'ICF':>10} | {'DeepGaze II':>12} | {'Delta (DG2 - ICF)':>18}")
        print("-" * 64)
        for label, k_name in [
            ("IG (bits/fix)", "IG"),
            ("IGE (%)", "IGE_percent"),
            ("LL (bits/fix)", "LL"),
            ("AUC (%)", "AUC"),
            ("sAUC (%)", "sAUC"),
            ("NSS", "NSS"),
        ]:
            v_icf = icf[k_name]
            v_dg2 = dg2[k_name]
            print(f"{label:<16} | {v_icf:>10.4f} | {v_dg2:>12.4f} | {v_dg2 - v_icf:>+18.4f}")

if __name__ == "__main__":
    main()
    
# def main() -> None:
#     """Run the full 10-fold leak-free MIT1003 evaluation and save JSON + text reports.

#     Workflow:
#         1. Loads OfficialDeepGazeII and the cached MIT1003 dataset + verified 10-fold split.
#         2. Fits (or loads cached) 10 leak-free CenterBias KDE models, each trained strictly on the 9 in-sample folds for readout head k.
#         3. Evaluates each native-resolution stimulus using ONLY its held-out readout head k,
#            accumulating IG, LL, AUC, sAUC, and NSS across all 1,003 images.
#         4. Loads (or computes and caches) the inter-observer gold-standard IG to obtain IGE (%).
#         5. Writes detailed per-image JSON results and a formatted text summary to results/metrics/.
#     """

#     ckpt_path = "checkpoints/DeepGazeII/deepgaze2_official.pt"
#     dataset_dir = "datasets"
#     metrics_dir = "results/metrics"

#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     print(f"Using device: {device}")

#     # 1. Load official DeepGaze II model and MIT1003 stimuli + fixations.
#     model = OfficialDeepGazeII.load(ckpt_path).to(device)
#     model.eval()
#     stimuli, fixations = pysaliency.get_mit1003(location=dataset_dir)

#     n_stimuli = len(stimuli)
#     # Retrieve the verified 10-fold partition (`chunks`) and reverse map (`head_for_image`).
#     chunks, head_for_image = get_mit1003_splits(n_stimuli)
#     adapter = PysaliencyDatasetAdapter(stimuli, fixations)

#     # 2. Fit (or load cached) 10 leak-free CenterBias KDEs (one per fold, trained ONLY on the other 9 folds).
#     os.makedirs(metrics_dir, exist_ok=True)
#     cb_cache_path = os.path.join(metrics_dir, "mit1003_fold_cb_params.json")
#     all_indices = np.arange(n_stimuli)

#     if os.path.exists(cb_cache_path):
#         with open(cb_cache_path, "r", encoding="utf-8") as f:
#             cb_params = json.load(f)
#         fold_cb_models = []
#         for k in range(10):
#             train_indices = np.setdiff1d(all_indices, chunks[k])
#             u_tr, v_tr, _ = adapter.normalized_fixations(train_indices)
#             fold_cb_models.append(
#                 CenterBias(u_tr, v_tr, cb_params[k]["bandwidth"], cb_params[k]["eps"], device=device)
#             )
#         print("Loaded cached fold-specific CenterBias parameters.")
#     else:
#         print("Fitting fold-specific CenterBias KDEs (Sec. 3.1, Eq. 2)...")
#         bandwidths = np.linspace(0.01, 0.12, 12)
#         epsilons = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
#         fold_cb_models = []
#         for k in tqdm(range(10), desc="Fitting fold CenterBias KDEs"):
#             # Exclude fold k so no held-out fixations leak into head k's center-bias prior.
#             train_indices = np.setdiff1d(all_indices, chunks[k])
#             cb_k = fit_center_bias(
#                 adapter,
#                 train_indices,
#                 bandwidths=bandwidths,
#                 epsilons=epsilons,
#                 device=device,
#                 verbose=(k == 0),  # Print CV hyperparameter selection details on the first fold.
#             )
#             fold_cb_models.append(cb_k)

#         with open(cb_cache_path, "w", encoding="utf-8") as f:
#             json.dump([cb.state() for cb in fold_cb_models], f, indent=2)

#     # Precompute image shapes and fixation arrays for fast sAUC negative sampling.
#     shapes = adapter.full_shapes
#     fix_n = adapter.fix_n
#     fix_x = adapter.fix_x
#     fix_y = adapter.fix_y

#     acc = MetricAccumulator()

#     # 3. Evaluate each image i using ONLY its held-out readout head k = head_for_image[i].
#     with torch.no_grad():
#         for i, stim in enumerate(tqdm(stimuli, desc="Evaluating MIT1003")):
#             img = stim.stimulus_data
#             # Convert grayscale stimuli to 3-channel RGB so VGG-19 input shape matches.
#             if img.ndim == 2:
#                 img = np.repeat(img[:, :, None], 3, axis=2)

#             H, W = img.shape[:2]
#             k = head_for_image[i]

#             # Evaluate fold k's leak-free center-bias log-density at image i's exact resolution.
#             log_cb_t = fold_cb_models[k].log_density((H, W))  # (H, W) float32 tensor on device.
#             log_cb = log_cb_t.cpu().numpy().astype(np.float64)

#             # Prepare input tensors: (1, 3, H, W) RGB image and (1, 1, H, W) log center-bias.
#             img_t = torch.from_numpy(img.astype(np.float32)).permute(2, 0, 1)[None].to(device)
#             cb_t = log_cb_t[None, None]

#             # Run forward pass across all 10 readout heads, then keep ONLY held-out head k.
#             _, member_maps = model(img_t, cb_t, return_members=True)  # (10, 1, H, W)
#             logp = member_maps[k, 0].cpu().numpy().astype(np.float64)

#             # Positive samples: human fixations recorded on image i.
#             pos_mask = fix_n == i
#             x = fix_x[pos_mask]
#             y = fix_y[pos_mask]

#             # Negative samples for sAUC: fixations from all OTHER images rescaled to (H, W).
#             neg_mask = ~pos_mask
#             other_n = fix_n[neg_mask]
#             neg_x = (fix_x[neg_mask] * (W / shapes[other_n, 1])).astype(int)
#             neg_y = (fix_y[neg_mask] * (H / shapes[other_n, 0])).astype(int)

#             # Compute IG, LL, AUC, sAUC, NSS (plus center-bias baselines) for image i.
#             m = image_metrics(logp, log_cb, x, y, neg_x, neg_y)
#             acc.add(i, m)

#     # 4. Compute inter-observer gold-standard IG (or load cached value if already computed).
#     os.makedirs(metrics_dir, exist_ok=True)
#     gold_cache_path = os.path.join(metrics_dir, "mit1003_gold_foldcb.json")

#     if os.path.exists(gold_cache_path):
#         with open(gold_cache_path, "r", encoding="utf-8") as f:
#             gold_data = json.load(f)
#         gold_ig = float(gold_data["gold_ig"])
#         print(f"Loaded cached gold-standard IG: {gold_ig:.4f} bits/fix")
#     else:
#         gold_ig = compute_mit1003_gold_ig(
#             stimuli, fixations, fold_cb_models, head_for_image, device=device
#         )
#         with open(gold_cache_path, "w", encoding="utf-8") as f:
#             json.dump({"gold_ig": gold_ig}, f, indent=2)

#     # 5. Aggregate metrics, save JSON + readable text report, and print summary.
#     summary = acc.summary(gold_ig=gold_ig)
#     summary["gold_ig"] = gold_ig

#     out_path = os.path.join(metrics_dir, "mit1003_eval.json")
#     with open(out_path, "w", encoding="utf-8") as f:
#         json.dump(
#             {"summary": summary, "per_image": acc.per_image},
#             f,
#             indent=2,   
#         )

#     report = "\n".join([
#         "=== DeepGaze II on MIT1003 (10-Fold Held-Out Evaluation, Fold-Specific CenterBias) ===",
#         f"Images evaluated : {summary['n_images']} ({summary['n_fixations']} fixations)",
#         f"IG   (bits/fix)  : {summary['IG']:.4f}  (Gold IG: {gold_ig:.4f})",
#         f"IGE  (%)         : {summary['IGE_percent']:.2f}%",
#         f"LL   (bits/fix)  : {summary['LL']:.4f}  (Centerbias: {summary['LL_cb']:.4f})",
#         f"AUC  (%)         : {summary['AUC']:.2f}%  (Centerbias: {summary['AUC_cb']:.2f}%)",
#         f"sAUC (%)         : {summary['sAUC']:.2f}%",
#         f"NSS              : {summary['NSS']:.4f}  (Centerbias: {summary['NSS_cb']:.4f})",
#     ])

#     summary_txt_path = os.path.join(metrics_dir, "mit1003_summary.txt")
#     with open(summary_txt_path, "w", encoding="utf-8") as f:
#         f.write(report + "\n")

#     print("\n" + report)
#     print(f"\nSaved JSON metrics to {out_path}")
#     print(f"Saved text summary to {summary_txt_path}")


# if __name__ == "__main__":
#     main()