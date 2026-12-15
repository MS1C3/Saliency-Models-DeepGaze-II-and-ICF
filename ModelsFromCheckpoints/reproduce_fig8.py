"""Compare DeepGaze II and ICF per-image IG scores from JSON evaluation files.

This module loads per-image evaluation results from results/mit1003_dg2_eval.json and results/mit1003_icf_eval.json,
extracts the "IG" (Information Gain relative to center bias, in bits/fixation) metric for each matching image ID,
dynamically counts which model outperforms the other (y > x vs. y < x),
computes sample means across all images, and renders Figure 8 with interactive zoom, pan, and hover tooltips.

Usage:
    Run directly from the command line using the default JSON file paths:
        $ python reproduce_fig8.py

    Or import and call programmatically with custom evaluation files:

        from reproduce_fig8 import plot_figure_8_from_json
        plot_figure_8_from_json(
            dg2_json_path="results/mit1003_dg2_eval.json",
            icf_json_path="results/mit1003_icf_eval.json",
            output_path="figure_8_recreation.png",
        )
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backend_bases import MouseEvent, ResizeEvent
from matplotlib.lines import Line2D

# Resolve ModelsFromCheckpoints/results/ relative to this script
SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results"

TOLERANCE = 1e-2  # Tolerance for floating-point equality checks.

# Plot color palette constants
BLUE = "#3182bd"
BLUE_BORDER = "#1f5a87"
BLUE_TEXT = "#1b6ca8"
BLUE_BG = "#eaf3fa"

RED = "#e65555"
RED_BORDER = "#a62b2b"
RED_TEXT = "#c9302c"
RED_BG = "#fceeee"

YELLOW = "#f4c430"
YELLOW_BORDER = "#997a00"

def load_paired_ig_scores(
    dg2_json_path: str | Path,
    icf_json_path: str | Path,
    metric: str = "IG",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load and align per-image metric scores from DeepGaze II and ICF JSON files.

    Reads the "per_image" dictionary from both evaluation files, verifies
    that both files contain the same image keys, sorts image IDs numerically,
    and returns aligned 1D NumPy arrays of the requested metric.

    Args:
        dg2_json_path: Path to the DeepGaze II evaluation JSON file.
        icf_json_path: Path to the ICF evaluation JSON file.
        metric: Per-image metric key to extract (defaults to "IG").

    Returns:
        A 3-tuple (icf_scores, dg2_scores, image_ids) where icf_scores and dg2_scores
        are aligned 1D float NumPy arrays and image_ids is the ordered list of image key strings.

    Raises:
        FileNotFoundError: If either JSON file does not exist.
        KeyError: If per_image or metric is missing in the JSON data.
        ValueError: If the two files have mismatched image IDs or empty records.
    """
    dg2_path = Path(dg2_json_path)
    icf_path = Path(icf_json_path)

    if not dg2_path.is_file():
        raise FileNotFoundError(f"DeepGaze II evaluation file not found: {dg2_path}")
    if not icf_path.is_file():
        raise FileNotFoundError(f"ICF evaluation file not found: {icf_path}")

    with dg2_path.open("r", encoding="utf-8") as f:
        dg2_per_image: dict[str, dict[str, float]] = json.load(f)["per_image"]

    with icf_path.open("r", encoding="utf-8") as f:
        icf_per_image: dict[str, dict[str, float]] = json.load(f)["per_image"]

    if not dg2_per_image or not icf_per_image:
        raise ValueError("One or both 'per_image' sections are empty.")

    # Ensure both evaluation files cover the exact same set of image IDs
    dg2_keys = set(dg2_per_image.keys())
    icf_keys = set(icf_per_image.keys())
    if dg2_keys != icf_keys:
        missing_in_dg2 = icf_keys - dg2_keys
        missing_in_icf = dg2_keys - icf_keys
        raise ValueError(
            f"Image ID mismatch between files. "
            f"Missing in DG2: {len(missing_in_dg2)}, Missing in ICF: {len(missing_in_icf)}"
        )

    # Sort keys numerically ("0", "1", ..., "1002") when possible.
    sorted_ids = sorted(
        dg2_keys,
        key=lambda k: int(k) if k.isdigit() else k,
    )

    icf_scores = np.array(
        [float(icf_per_image[img_id][metric]) for img_id in sorted_ids],
        dtype=float,
    )
    dg2_scores = np.array(
        [float(dg2_per_image[img_id][metric]) for img_id in sorted_ids],
        dtype=float,
    )

    return icf_scores, dg2_scores, sorted_ids

def plot_figure_8_from_json(
    dg2_json_path: str | Path = RESULTS_DIR / "mit1003_dg2_eval.json",
    icf_json_path: str | Path = RESULTS_DIR / "mit1003_icf_eval.json",
    output_path: str | Path = RESULTS_DIR / "figure_8_recreation.png",
    show: bool = True,
) -> dict[str, float | int]:
    """Generate and save Figure 8 directly from per-image JSON evaluation results.

    Extracts per-image Information Gain (IG) values for both models,
    counts how many images fall above (DeepGaze II > ICF) vs. below (ICF > DeepGaze II) the identity line (y = x),
    computes the dataset mean of each model, and saves a responsive 300 DPI scatter plot
    with interactive scroll-wheel zoom, click-drag pan, and point hover tooltips.

    Args:
        dg2_json_path: Path to DeepGaze II evaluation JSON.
        icf_json_path: Path to ICF evaluation JSON.
        output_path: Destination path for the saved PNG image.
        show: Whether to open the interactive Matplotlib GUI window.

    Returns:
        A dictionary containing computed comparison statistics:
        n_total, n_dg2_better, n_icf_better, n_ties,
        mean_icf, and mean_dg2.
    """
    # Load paired per-image IG values (x = ICF, y = DeepGaze II) and image indices.
    x, y, image_ids = load_paired_ig_scores(
        dg2_json_path=dg2_json_path,
        icf_json_path=icf_json_path,
        metric="IG",
    )
    ids_arr = np.asarray(image_ids)

    # Compute Comparison Statistics Directly from Per-Image IG.
    n_total = int(x.size)

    # Partition points above (DeepGaze II better) vs. below (ICF better) y = x.
    ties_mask = np.isclose(x, y, rtol=0.0, atol=TOLERANCE)
    dg2_better_mask = (y > x) & ~ties_mask
    icf_better_mask = (x > y) & ~ties_mask

    x_above, y_above, ids_above = x[dg2_better_mask], y[dg2_better_mask], ids_arr[dg2_better_mask]
    x_below, y_below, ids_below = x[icf_better_mask], y[icf_better_mask], ids_arr[icf_better_mask]
    x_ties, y_ties, ids_ties = x[ties_mask], y[ties_mask], ids_arr[ties_mask]

    n_dg2_better = int(np.sum(dg2_better_mask))
    n_icf_better = int(np.sum(icf_better_mask))
    n_ties = int(np.sum(ties_mask))

    pct_dg2_better = (n_dg2_better / n_total) * 100.0
    pct_icf_better = (n_icf_better / n_total) * 100.0

    # Compute overall dataset means across all evaluated images.
    mean_icf = float(np.mean(x))
    mean_dg2 = float(np.mean(y))

    # Figure & Axes Setup.
    base_w = 8.2
    base_h = 6.0
    dot_size = 40

    # Use standard 100 DPI for crisp native HiDPI window rendering (savefig still exports at 300 DPI).
    fig, ax = plt.subplots(figsize=(base_w, base_h), dpi=100, constrained_layout=True)
    ax.grid(True, linestyle="-", alpha=0.6, color="#e5e5e5", zorder=0)

    # Set axis bounds (auto-expands cleanly if data exceeds default range)
    xmin = min(-1.5, float(np.floor(x.min() * 2) / 2))
    xmax = max(3.0, float(np.ceil(x.max() * 2) / 2))
    ymin = min(-1.5, float(np.floor(y.min() * 2) / 2))
    ymax = max(4.0, float(np.ceil(y.max() * 2) / 2))

    # Plot dashed y = x reference line extended far beyond default bounds so panning never clips it.
    diag_line, = ax.plot(
        [-50.0, 50.0],
        [-50.0, 50.0],
        linestyle="--",
        color="#111111",
        linewidth=1.6,
        zorder=2,
    )

    # Plot blue dots (DeepGaze II > ICF) and red dots (ICF > DeepGaze II).
    sc_above = ax.scatter(
        x_above,
        y_above,
        s=dot_size,
        color=BLUE,
        alpha=0.85,
        edgecolors=BLUE_BORDER,
        linewidths=0.6,
        zorder=3,
    )
    sc_below = ax.scatter(
        x_below,
        y_below,
        s=dot_size,
        color=RED,
        alpha=0.85,
        edgecolors=RED_BORDER,
        linewidths=0.6,
        zorder=3,
    )

    # Plot exact ties (if any exist) in neutral gray on the diagonal.
    sc_ties = None
    if n_ties > 0:
        sc_ties = ax.scatter(
            x_ties,
            y_ties,
            s=dot_size,
            color=YELLOW,
            alpha=0.85,
            edgecolors=YELLOW_BORDER,
            linewidths=0.6,
            zorder=3,
        )

    # Highlight overall dataset mean performance with a gold star marker.
    sc_star = ax.scatter(
        [mean_icf],
        [mean_dg2],
        s=210,
        marker="*",
        facecolor=YELLOW,
        edgecolor="#000000",
        linewidth=1.3,
        zorder=5,
    )

    # Point to the computed mean coordinates with a dynamically offset label.
    ann_mean = ax.annotate(
        f"Mean: ({mean_icf:.2f}, {mean_dg2:.2f}) bits/fixation",
        xy=(mean_icf, mean_dg2),
        xytext=(mean_icf + 0.72, mean_dg2 - 0.40),
        arrowprops=dict(arrowstyle="-", color="#111111", lw=1.1, shrinkA=0, shrinkB=5),
        fontsize=9.5,
        color="#111111",
        zorder=6,
    )

    # Dynamic summary callout boxes in relative axes coordinates (0.0 to 1.0).
    txt_dg2 = ax.text(
        0.06,
        0.86,
        f"$\\mathbf{{DeepGaze\\ II\\ better}}$\n{n_dg2_better} / {n_total} images ({pct_dg2_better:.1f}%)",
        transform=ax.transAxes,
        fontsize=10,
        color=BLUE_TEXT,
        linespacing=1.35,
        bbox=dict(boxstyle="square,pad=0.35", facecolor=BLUE_BG, edgecolor="none", alpha=0.9),
        zorder=4,
    )

    txt_icf = ax.text(
        0.56,
        0.25,
        f"$\\mathbf{{ICF\\ better}}$\n{n_icf_better} / {n_total} images ({pct_icf_better:.1f}%)",
        transform=ax.transAxes,
        fontsize=10,
        color=RED_TEXT,
        linespacing=1.35,
        bbox=dict(boxstyle="square,pad=0.35", facecolor=RED_BG, edgecolor="none", alpha=0.9),
        zorder=4,
    )

    # Configure axis limits, tick intervals, and tick styling.
    ax.set_xlim([xmin, xmax])
    ax.set_ylim([ymin, ymax])
    ax.set_xticks(np.arange(np.ceil(xmin * 2) / 2, xmax + 0.01, 0.5))
    ax.set_yticks(np.arange(np.ceil(ymin * 2) / 2, ymax + 0.01, 0.5))
    ax.tick_params(axis="both", labelsize=9.5, length=4, color="#333333")

    # Set descriptive x-axis and y-axis labels.
    xlabel = ax.set_xlabel(
        "ICF performance\n(Information gain relative to center bias, bits/fixation)",
        fontsize=10.5,
        labelpad=8,
        color="#111111",
    )
    ylabel = ax.set_ylabel(
        "DeepGaze II performance\n(Information gain relative to center bias, bits/fixation)",
        fontsize=10.5,
        labelpad=8,
        color="#111111",
    )

    # Build legend dynamically from computed counts and means.
    legend_elements = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=BLUE,
            markeredgecolor=BLUE_BORDER,
            markeredgewidth=0.6,
            markersize=6.5,
            label=f"DeepGaze II > ICF ({n_dg2_better} images)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=RED,
            markeredgecolor=RED_BORDER,
            markeredgewidth=0.6,
            markersize=6.5,
            label=f"ICF > DeepGaze II ({n_icf_better} images)",
        ),
        Line2D(
            [0],
            [0],
            linestyle="--",
            color="#111111",
            lw=1.4,
            label="Equal performance (y = x)",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            color="w",
            markerfacecolor=YELLOW,
            markeredgecolor="#000000",
            markeredgewidth=1.0,
            markersize=11,
            label=f"Mean performance (ICF: {mean_icf:.2f}, DeepGaze II: {mean_dg2:.2f})",
        ),
    ]

    if n_ties > 0:
        legend_elements.insert(
            2,
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=YELLOW,
                markeredgecolor=YELLOW_BORDER,
                markeredgewidth=0.6,
                markersize=6.5,
                label=f"Similar performance ({n_ties} images, tol={TOLERANCE:g})",
            ),
        )

    leg = ax.legend(
        handles=legend_elements,
        loc="lower right",
        bbox_to_anchor=(0.985, 0.015),
        frameon=True,
        facecolor="#ffffff",
        framealpha=0.95,
        edgecolor="#cccccc",
        fontsize=8.5,
        borderpad=0.5,
        labelspacing=0.45,
        handlelength=1.8,
        handletextpad=0.7,
    )

    # Render publication-style caption beneath the x-axis label.
    caption = (
        r"$\mathbf{Figure\ 8:\ Performances\ of\ DeepGaze\ II\ and\ ICF\ on\ MIT1003.}$ Each point corresponds to one image," + "\n"
        "with the performance of DeepGaze II (y-axis) and the ICF model (x-axis) on that image expressed as\n"
        "information gain relative to the center bias. For images above the diagonal (blue dots) DeepGaze II is\n"
        "better than the ICF model, while for images below the diagonal (red dots) the ICF model is better."
    )
    sup_caption = fig.supxlabel(caption, fontsize=9.0, color="#111111", linespacing=1.35)

    # Interactive hover tooltip (hidden during PNG export, shown on mouseover).
    hover_annot = ax.annotate(
        "",
        xy=(0, 0),
        xytext=(12, 12),
        textcoords="offset points",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#222222", edgecolor="#555555", alpha=0.92),
        color="#ffffff",
        fontsize=8.5,
        fontweight="bold",
        zorder=10,
    )
    hover_annot.set_visible(False)

    scatter_groups = [(sc_above, x_above, y_above, ids_above), (sc_below, x_below, y_below, ids_below)]
    if sc_ties is not None:
        scatter_groups.append((sc_ties, x_ties, y_ties, ids_ties))

    # Track pixel-anchored click-drag state so axis span stays strictly constant during pan.
    pan_state = {"pressed": False, "x_pix": 0.0, "y_pix": 0.0, "xlim": (xmin, xmax), "ylim": (ymin, ymax)}

    def on_scroll(event: MouseEvent) -> None:
        """Zoom in/out centered at the mouse cursor when scrolling the wheel."""
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return
        scale_factor = 0.82 if event.button == "up" else 1.22
        cur_xlim = ax.get_xlim()
        cur_ylim = ax.get_ylim()

        new_w = (cur_xlim[1] - cur_xlim[0]) * scale_factor
        new_h = (cur_ylim[1] - cur_ylim[0]) * scale_factor
        relx = (cur_xlim[1] - event.xdata) / (cur_xlim[1] - cur_xlim[0])
        rely = (cur_ylim[1] - event.ydata) / (cur_ylim[1] - cur_ylim[0])

        ax.set_xlim([event.xdata - new_w * (1 - relx), event.xdata + new_w * relx])
        ax.set_ylim([event.ydata - new_h * (1 - rely), event.ydata + new_h * rely])
        fig.canvas.draw_idle()

    def on_press(event: MouseEvent) -> None:
        """Start drag-panning on left-click inside the plot axes (when toolbar mode is idle)."""
        if event.inaxes != ax or event.button != 1:
            return
        if getattr(fig.canvas.toolbar, "mode", "") != "":
            return
        # Freeze constrained_layout once user begins panning so axis box never shifts
        if fig.get_layout_engine() is not None:
            fig.set_layout_engine("none")
        pan_state["pressed"] = True
        pan_state["x_pix"] = event.x
        pan_state["y_pix"] = event.y
        pan_state["xlim"] = ax.get_xlim()
        pan_state["ylim"] = ax.get_ylim()

    def on_release(event: MouseEvent) -> None:
        """Stop drag-panning when mouse button is released."""
        pan_state["pressed"] = False

    def on_motion(event: MouseEvent) -> None:
        """Handle both pixel-locked panning and hover tooltips showing image index."""
        if pan_state["pressed"]:
            bbox = ax.get_window_extent()
            if bbox.width > 0 and bbox.height > 0:
                x0, x1 = pan_state["xlim"]
                y0, y1 = pan_state["ylim"]
                dx = (event.x - pan_state["x_pix"]) * (x1 - x0) / bbox.width
                dy = (event.y - pan_state["y_pix"]) * (y1 - y0) / bbox.height
                ax.set_xlim(x0 - dx, x1 - dx)
                ax.set_ylim(y0 - dy, y1 - dy)
                fig.canvas.draw_idle()
            return

        if event.inaxes != ax:
            if hover_annot.get_visible():
                hover_annot.set_visible(False)
                fig.canvas.draw_idle()
            return

        for sc, xs, ys, ids in scatter_groups:
            cont, ind = sc.contains(event)
            if cont:
                idx = ind["ind"][0]
                px, py = xs[idx], ys[idx]
                hover_annot.xy = (px, py)
                hover_annot.set_text(f"Image #{ids[idx]}\nICF: {px:.3f} | DG2: {py:.3f}")
                # Flip tooltip offset near the top/right edges so it stays inside the frame
                x_mid = sum(ax.get_xlim()) / 2
                y_mid = sum(ax.get_ylim()) / 2
                offset_x = -115 if px > x_mid else 12
                offset_y = -32 if py > y_mid else 12
                hover_annot.set_position((offset_x, offset_y))
                hover_annot.set_visible(True)
                fig.canvas.draw_idle()
                return

        if hover_annot.get_visible():
            hover_annot.set_visible(False)
            fig.canvas.draw_idle()

    def on_resize(event: ResizeEvent) -> None:
        """Proportionally scale fonts, markers, and lines when window resizes."""
        w_in, h_in = fig.get_size_inches()
        scale = min(w_in / base_w, h_in / base_h)
        scale = max(0.45, min(scale, 1.5))

        xlabel.set_fontsize(10.5 * scale)
        ylabel.set_fontsize(10.5 * scale)
        sup_caption.set_fontsize(9.0 * scale)
        ax.tick_params(axis="both", labelsize=9.5 * scale, length=4 * scale)

        txt_dg2.set_fontsize(10.0 * scale)
        txt_icf.set_fontsize(10.0 * scale)
        ann_mean.set_fontsize(9.5 * scale)

        for text in leg.get_texts():
            text.set_fontsize(8.5 * scale)
        for handle in leg.legend_handles:
            if hasattr(handle, "set_markersize"):
                orig = 11 if handle.get_marker() == "*" else 6.5
                handle.set_markersize(orig * scale)

        sc_above.set_sizes([dot_size * (scale ** 2)])
        sc_below.set_sizes([dot_size * (scale ** 2)])
        if sc_ties is not None:
            sc_ties.set_sizes([dot_size * (scale ** 2)])
        sc_star.set_sizes([210 * (scale ** 2)])
        diag_line.set_linewidth(1.6 * scale)

    fig.canvas.mpl_connect("scroll_event", on_scroll)
    fig.canvas.mpl_connect("button_press_event", on_press)
    fig.canvas.mpl_connect("button_release_event", on_release)
    fig.canvas.mpl_connect("motion_notify_event", on_motion)
    fig.canvas.mpl_connect("resize_event", on_resize)

    # Export high-resolution PNG before opening the interactive GUI window.
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    if show:
        plt.show()

    return {
        "n_total": n_total,
        "n_dg2_better": n_dg2_better,
        "n_icf_better": n_icf_better,
        "n_ties": n_ties,
        "mean_icf": mean_icf,
        "mean_dg2": mean_dg2,
    }

if __name__ == "__main__":
    summary = plot_figure_8_from_json(
        dg2_json_path=RESULTS_DIR / "mit1003_dg2_eval.json",
        icf_json_path=RESULTS_DIR / "mit1003_icf_eval.json",
        output_path=RESULTS_DIR / "figure_8_recreation.png",
    )
    print("Comparison summary:", summary)
