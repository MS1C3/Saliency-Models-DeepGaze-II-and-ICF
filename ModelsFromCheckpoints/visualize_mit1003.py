"""
This file is just purely for rendering the images that are used for comparing fixations and predictions of ICF and DeepGaze II
on a deeper level.
Each image includes:
    - The image ID
    - The original image alongside its fixations from the subjects, DeepGaze II and ICF
    - The ground truth map (that is the human fixations blurred into a saliency map)
    - The produced saliency maps
"""

from pathlib import Path
import argparse
import json

import numpy as np

# Compatibility shim for pysaliency under NumPy 2.x.
if not hasattr(np, "string_"):
    np.string_ = np.bytes_

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from scipy.ndimage import gaussian_filter
from tqdm import tqdm
import pysaliency

from eval_mit1003 import (
    MODEL_CONFIGS,
    PROJECT_ROOT,
    SCRIPT_DIR,
    PysaliencyDatasetAdapter,
    get_or_fit_fold_centerbiases,
)
from utilities.folds_helpers.splits import get_mit1003_splits, MODEL_SPLIT_SEEDS

##THis is just the direction your images wil come
RESULTS_DIR = SCRIPT_DIR / "results"

TOLERANCE = 1e-2  # for comparing IG scores.
GROUND_TRUTH_SIGMA = 30  # blur (in pixels) used to turn the human fixation points into a smooth map.
#I personally took 30, as then on a 1024pixel picture it corresponds to roughly 1 degree. Don't know what the paper says, so I mark this as a TODO!


def ground_truth_map(human_x, human_y, height, width):
    """Put a 1 on every human fixation and after that we blur it, so we get a saliency map we can compare to the models themselves as a ground truth"""
    fixation_map = np.zeros((height, width))
    for x, y in zip(human_x, human_y):
        fixation_map[min(int(y), height - 1), min(int(x), width - 1)] += 1
    blurred = gaussian_filter(fixation_map, sigma=GROUND_TRUTH_SIGMA)
    return blurred / blurred.max()


def top_peaks(logp, n, radius):
    """This medthod will return the (x, y) positions of the n highest peaks of a map, at least `radius` pixels apart."""
    work = logp.copy()
    height, width = work.shape
    peaks = []
    for _ in range(n):
        y, x = divmod(int(np.argmax(work)), width)
        if work[y, x] == -np.inf:
            break
        peaks.append((x, y))
        work[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1] = -np.inf
    return np.array(peaks).reshape(-1, 2)


def load_scores(model_key):
    """Basically it reads the will return {image ID (str): {"IG", "AUC", "sAUC", "NSS", ...}} from the eval JSON, or {} if that file does not exist yet."""
    path = RESULTS_DIR / MODEL_CONFIGS[model_key]["eval_json"]
    if not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        per_image = json.load(f)["per_image"]
    return per_image


def better_model(scores, image_id):
    """Return "DeepGaze II", "ICF" or "Equal" (IG differs by <= TOLERANCE) for this image."""
    dg2_ig = scores["deepgaze2"][str(image_id)]["IG"]
    icf_ig = scores["icf"][str(image_id)]["IG"]
    if abs(dg2_ig - icf_ig) <= TOLERANCE:
        return "Equal"
    return "DeepGaze II" if dg2_ig > icf_ig else "ICF"


def plot_image(img, image_id, human_x, human_y, logps, scores, n_pred, out_path):
    """This whole ah method is basically for plotting the picture we want using matplotlib"""
    height, width = img.shape[:2]
    radius = int(0.08 * min(height, width))
    fig, axes = plt.subplots(1, 5, figsize=(25, 5), constrained_layout=True)

    # 1. First the Clean image ofcourse with the image ID.
    axes[0].imshow(img.astype(np.uint8))
    axes[0].set_title("Image ID: " + str(image_id))

    # 2. Secondly, we want the image with human, DeepGaze II and ICF fixations fully on them.
    dg2_fix = top_peaks(logps["deepgaze2"], n_pred, radius)
    icf_fix = top_peaks(logps["icf"], n_pred, radius)
    axes[1].imshow(img.astype(np.uint8))
    axes[1].scatter(human_x, human_y, s=20, c="#39ff6a", edgecolors="black", linewidths=0.4,
                    label="Human (" + str(len(human_x)) + ")")
    axes[1].scatter(dg2_fix[:, 0], dg2_fix[:, 1], s=60, c="#1e90ff", edgecolors="white",
                    label="DeepGaze II (" + str(len(dg2_fix)) + ")")
    axes[1].scatter(icf_fix[:, 0], icf_fix[:, 1], s=60, c="#ff2d2d", edgecolors="white",
                    label="ICF (" + str(len(icf_fix)) + ")")
    axes[1].set_xlim(0, width)
    axes[1].set_ylim(height, 0)
    axes[1].legend(loc="lower center", ncol=3, fontsize=8)
    title = "Fixations"
    if str(image_id) in scores["deepgaze2"] and str(image_id) in scores["icf"]:
        diff = abs(scores["deepgaze2"][str(image_id)]["IG"] - scores["icf"][str(image_id)]["IG"])
        winner = better_model(scores, image_id)
        if winner == "Equal":
            title += f"\nEqual (difference <= {TOLERANCE} bits/fixation)"
        else:
            title += "\nBetter: " + winner + " by " + str(round(diff, 2)) + " bits/fixation"
    axes[1].set_title(title)

    # 3. Then as a third here is the ground truth: what the humans actually looked at, which is shown as a saliency map.
    truth = ground_truth_map(human_x, human_y, height, width)
    axes[2].imshow(truth, cmap="viridis_r")
    # Fixed levels above 0, otherwise matplotlib also draws a line where the blur ends in exact zeros.
    axes[2].contour(np.arange(width), np.arange(height), truth, levels=[0.25, 0.5, 0.75], colors="black", linewidths=1)
    axes[2].set_title("Ground truth\n(" + str(len(human_x)) + " human fixations, blur " + str(GROUND_TRUTH_SIGMA) + " px)")

    # Then as a 4 and 5 we want to plot the Saliency maps to see what both produced.
    for ax, key, name in [(axes[3], "deepgaze2", "DeepGaze II"), (axes[4], "icf", "ICF")]:
        density = np.exp(logps[key] - logps[key].max())
        ax.imshow(density, cmap="viridis_r")  # yellow = low, purple = high
        ax.contour(np.arange(width), np.arange(height), density, levels=3, colors="black", linewidths=1)
        title = name + " saliency"
        if str(image_id) in scores[key]:
            s = scores[key][str(image_id)]
            title += "\nIG " + str(round(s["IG"], 2)) + " bits/fix | AUC " + str(round(s["AUC"] * 100, 1))
            title += "% | sAUC " + str(round(s["sAUC"] * 100, 1)) + "% | NSS " + str(round(s["NSS"], 2))
        ax.set_title(title)

    for ax in axes:
        ax.axis("off")
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--indices", type=int, nargs="+", help="Image IDs to plot (default: all).")
    parser.add_argument("--limit", type=int, help="Only plot the first N images.")
    parser.add_argument("--n-pred-fix", type=int, default=10, help="Predicted fixations per model.")
    parser.add_argument("--highest", type=int, help="Only plot the N images with the biggest win for each model.")
    parser.add_argument("--out-dir", help="Default: 'Image verification' (or 'Highest difference' with --highest).")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    default_dir = "Highest difference" if args.highest else "Image verification"
    out_dir = Path(args.out_dir) if args.out_dir else PROJECT_ROOT / default_dir
    suffix = " wins" if args.highest else " better"
    for folder in ["DeepGaze II" + suffix, "ICF" + suffix, "Equal"]:
        (out_dir / folder).mkdir(parents=True, exist_ok=True)

    stimuli, fixations = pysaliency.get_mit1003(location=str(PROJECT_ROOT / "datasets"))
    adapter = PysaliencyDatasetAdapter(stimuli, fixations)
    n_stimuli = len(stimuli)

    image_ids = args.indices if args.indices else list(range(n_stimuli))
    if args.limit:
        image_ids = image_ids[:args.limit]

    # Here for each model we load with its fold split and fold-specific center biases (same as eval_mit1003.py).
    models = {}
    scores = {}
    for key, cfg in MODEL_CONFIGS.items():
        chunks, head_for_image = get_mit1003_splits(n_stimuli, model=key)
        center_biases = get_or_fit_fold_centerbiases(
            adapter, chunks, n_stimuli, str(SCRIPT_DIR / "checkpoints" / "metrics"),
            MODEL_SPLIT_SEEDS[key], device)
        model = cfg["loader"](cfg["ckpt_path"]).to(device).eval()
        models[key] = (model, head_for_image, center_biases)
        scores[key] = load_scores(key)
        if not scores[key]:
            raise FileNotFoundError("Please make sure to run eval_mit1003.py first, missing " + cfg["eval_json"] + "So please fix this first thank you :)")

    if args.highest:
        # Positive difference = DeepGaze II wins, negative = ICF wins.
        diff = {int(k): v["IG"] - scores["icf"][k]["IG"] for k, v in scores["deepgaze2"].items()}
        ranked = sorted(diff, key=diff.get)
        image_ids = ranked[::-1][:args.highest] + ranked[:args.highest]

    with torch.no_grad():
        for image_id in tqdm(image_ids, desc="Plotting"):
            img = stimuli[image_id].stimulus_data
            if img.ndim == 2:
                img = np.repeat(img[:, :, None], 3, axis=2)
            height, width = img.shape[:2]
            img_t = torch.from_numpy(img.astype(np.float32)).permute(2, 0, 1)[None].to(device)

            logps = {}
            for key, (model, head_for_image, center_biases) in models.items():
                head = head_for_image[image_id]
                log_cb = center_biases[head].log_density((height, width))[None, None]
                _, member_maps = model(img_t, log_cb, members=[head], return_members=True)
                logps[key] = member_maps[0, 0].cpu().numpy().astype(np.float64)

            human_x, human_y, _ = adapter.fixations(image_id)
            winner = better_model(scores, image_id)
            folder = out_dir / (winner if winner == "Equal" else winner + suffix)
            out_path = folder / ("ImageID_" + str(image_id) + ".png")
            plot_image(img, image_id, human_x, human_y, logps, scores, args.n_pred_fix, out_path)
    #Just for the sake of progress for me
    print("Saved " + str(len(image_ids)) + " figures to " + str(out_dir))


if __name__ == "__main__":
    main()
