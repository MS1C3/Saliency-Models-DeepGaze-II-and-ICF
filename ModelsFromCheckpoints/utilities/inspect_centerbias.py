"""
Visualize and save the spatial center-bias template (centerbias.npy) used by DeepGaze II and ICF.

Loads the 2D center-bias array from checkpoints/centerbias.npy, prints its shape, dtype,
and value range, renders a side-by-side comparison in log-density and probability space,
and saves the resulting figure to results/centerbias.png.

Usage:
    python ModelsFromCheckpoints/utilities/inspect_centerbias.py
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

def resolve_project_root(start_path: Path) -> Path:
    """Walk upward from start_path to locate the project directory containing checkpoints/.

    Args:
        start_path: Resolved filesystem path to the current Python script (Path(__file__).resolve()).
    Returns:
        The Path to the directory containing checkpoints/ (e.g., ModelsFromCheckpoints/), or start_path.parents[1] as a fallback.
    """
    for parent in [start_path.parent, *start_path.parents]:
        if (parent / "checkpoints").is_dir():
            return parent
    return start_path.parents[1]

PROJECT_ROOT = resolve_project_root(Path(__file__).resolve())
DEFAULT_CB_PATH = PROJECT_ROOT / "checkpoints/centerbias.npy"
DEFAULT_OUT_PATH = PROJECT_ROOT / "results/centerbias.png"

def visualize_centerbias(cb_path: str | Path = DEFAULT_CB_PATH, out_path: str | Path = DEFAULT_OUT_PATH, show: bool = True) -> None:
    """Load, plot, and save the 2D center-bias template in log-density and probability space.

    Args:
        cb_path: Filesystem path to the 2D NumPy .npy center-bias template file.
        out_path: Destination image path (e.g., ModelsFromCheckpoints/results/centerbias.png).
        show: If True, opens the interactive matplotlib window after saving.
    """
    cb_path = Path(cb_path)
    out_path = Path(out_path)

    if not cb_path.exists():
        print(f"[SKIP] centerbias file not found at {cb_path}")
        return

    cb = np.load(cb_path)
    print(f"shape={cb.shape}, dtype={cb.dtype}, min={cb.min():.3f}, max={cb.max():.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    im0 = axes[0].imshow(cb, cmap="hot")
    axes[0].set_title("Log-Density (raw centerbias.npy)")
    plt.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(np.exp(cb), cmap="hot")
    axes[1].set_title("Probability Density exp(cb)")
    plt.colorbar(im1, ax=axes[1])

    plt.tight_layout()

    # Ensure results/ exists and write the figure before plt.show() clears the canvas.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Saved visualization to {out_path}")

    if show:
        plt.show()
    plt.close(fig)

if __name__ == "__main__":
    visualize_centerbias()
