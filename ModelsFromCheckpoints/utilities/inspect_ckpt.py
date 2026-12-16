"""
Inspect variable names, shapes, and dtypes inside TensorFlow checkpoints for ICF and DeepGaze II.

This utility uses TensorFlow's low-level CheckpointReader (tf.train.load_checkpoint)
to read variable metadata directly from .index / .data-* checkpoint shards,
and optionally parses the serialized MetaGraphDef protobuf in .meta—all without reconstructing or executing the original TensorFlow computation graph.

Supports inspecting either model individually or both sequentially via CLI arguments,
and automatically resolves PROJECT_ROOT regardless of where the script is placed within the repository.

Checkpoint Bundle Files (per model prefix, e.g., ICF.ckpt / DeepGazeII.ckpt):
    - <prefix>.index:
        Structure: Sorted binary key-value table (SSTable) mapping each variable name (key)
            to a BundleEntryProto record containing dtype, shape, shard_id, byte offset, and byte size.
        Usage: Read immediately by tf.train.load_checkpoint() to list all tensor names, shapes,
            and dtypes without loading any weights into RAM.

    - <prefix>.data-00000-of-*:
        Structure: Contiguous raw binary data shard(s) storing the actual serialized tensor
            buffers (weights, biases, and scalars) laid out back-to-back.
        Usage: Read selectively on demand only when reader.get_tensor(name) is called
            (e.g., when --show-scalars jumps to a scalar's byte offset and reads its exact bytes).

    - <prefix>.meta:
        Structure: Serialized Protocol Buffer (MetaGraphDef) containing the full TensorFlow
            computation graph (nodes, ops, collections, and signatures).
        Usage: Completely ignored by CheckpointReader, since inspecting stored tensors does
            not require reconstructing or executing the computation graph.

Usage:
    python ModelsFromCheckpoints/utilities/inspect_ckpt.py                                              # Inspects both ICF and DeepGaze II variables
    python ModelsFromCheckpoints/utilities/inspect_ckpt.py --model icf                                  # ICF variables only
    python ModelsFromCheckpoints/utilities/inspect_ckpt.py --model deepgaze2                            # DeepGaze II variables only
    python ModelsFromCheckpoints/utilities/inspect_ckpt.py --model both --show-scalars                  # Inspects both and prints scalar values
    python ModelsFromCheckpoints/utilities/inspect_ckpt.py --model <icf or deepgaze2> --inspect-meta    # Also dumps all .meta graph nodes for ICF or DeepGaze II
    python ModelsFromCheckpoints/utilities/inspect_ckpt.py --model <icf or deepgaze2> --inspect-meta --meta-filter saliency_map_0   # Filters .meta nodes by substring
"""

import argparse
from pathlib import Path
import tensorflow as tf


def resolve_project_root(start_path: Path) -> Path:
    """Walk upward from `start_path` to locate the repository root containing `checkpoints/`.

    Traverses parent directories starting from start_path.parent until a directory containing a checkpoints/ folder is found.
    This makes the script resilient to being moved between subdirectories (e.g., utilities/ vs. utilities/folds_helpers/).

    Args:
        start_path: Resolved filesystem path to the current Python script (Path(__file__).resolve()).

    Returns:
        The Path to the project root directory containing checkpoints/,
        or start_path.parents[2] as a safe fallback if checkpoints/ does not exist yet.
    """
    for parent in [start_path.parent, *start_path.parents]:
        if (parent / "checkpoints").is_dir():
            return parent
    return start_path.parents[2]

# Anchor all checkpoint paths to the detected repository root.
PROJECT_ROOT = resolve_project_root(Path(__file__).resolve())

# Registry mapping CLI model keys to their TensorFlow checkpoint file prefixes.
# (TensorFlow checkpoint loaders expect the prefix without `.index` or `.data-*` extensions).
CHECKPOINT_PATHS: dict[str, Path] = {
    "icf": PROJECT_ROOT / "checkpoints/ICF/ICF.ckpt",
    "deepgaze2": PROJECT_ROOT / "checkpoints/DeepGazeII/DeepGazeII.ckpt",
}


def inspect_checkpoint(model_name: str, ckpt_path: Path, show_scalars: bool = False) -> None:
    """Read and print all stored tensor names, shapes, and dtypes from a TensorFlow checkpoint.

    Opens the checkpoint via `tf.train.load_checkpoint` (returning a `CheckpointReader`),
    retrieves the full variable-to-shape and variable-to-dtype dictionaries, and prints
    each tensor in alphabetical order so ensemble heads (`0..9`) group cleanly.

    Args:
        model_name: Human-readable display label for the model (e.g., `"ICF"` or `"DEEPGAZE2"`).
        ckpt_path: Path prefix to the TensorFlow checkpoint (excluding `.index` / `.data-*` suffix).
        show_scalars: If True, extracts and prints the float/int value of 0-dimensional
            scalar tensors (`shape=[]`), such as finalizer parameters `alpha` and `sigma`.
    """
    # TensorFlow splits checkpoints into <prefix>.index and <prefix>.data-00000-of-00001.
    # Checking for .index confirms the checkpoint exists before invoking the C++ reader.
    index_file = Path(f"{ckpt_path}.index")
    if not index_file.exists():
        print(f"[SKIP] {model_name}: checkpoint not found at {ckpt_path}")
        return

    # Open a read-only CheckpointReader without initializing a TF session or graph.
    reader = tf.train.load_checkpoint(str(ckpt_path))
    var_to_shape = reader.get_variable_to_shape_map() # .index file
    var_to_dtype = reader.get_variable_to_dtype_map() # .index file

    print("=" * 100)
    print(f"{model_name} | Found {len(var_to_shape)} variables in {ckpt_path}")
    print("=" * 100)

    # Sort variable names lexicographically so readout_network_0..9 and saliency_map_0..9 align.
    for name in sorted(var_to_shape):
        shape = var_to_shape[name]
        dtype = var_to_dtype[name].name
        line = f"  {name:65s} | shape={str(shape):20s} | dtype={dtype}"

        # Optionally display scalar parameters (e.g., finalizer alpha and sigma).
        # Scalar tensors have an empty shape list ([]); fetch their concrete value if requested.
        if show_scalars and len(shape) == 0:
            val = reader.get_tensor(name).item() # .data-* file
            line += f" | val={val:.6f}"

        print(line)
    print()

def inspect_meta_graph(model_name: str, ckpt_path: Path, filter_substr: str | None = None) -> None:
    """Parse and print operation nodes from a TensorFlow `.meta` MetaGraphDef file.

    Reads the serialized `MetaGraphDef` Protocol Buffer directly from `<ckpt_path>.meta`
    without reconstructing or executing a TensorFlow computation graph, listing node names,
    op types, and input tensor dependencies (useful for verifying architectural constants
    such as Gaussian blur kernel taps or PCA projection ops).

    Args:
        model_name: Human-readable display label for the model (e.g., `"ICF"` or `"DEEPGAZE2"`).
        ckpt_path: Path prefix to the TensorFlow checkpoint (excluding `.meta` suffix).
        filter_substr: Optional case-insensitive substring to filter operation names
            (e.g., `"saliency_map_0"` or `"color_pca"`). If None, prints all nodes.
    """
    meta_file = Path(f"{ckpt_path}.meta")
    if not meta_file.exists():
        print(f"[SKIP] {model_name}: .meta file not found at {meta_file}")
        return

    # Parse the raw MetaGraphDef protobuf directly from disk without importing into a tf.Graph.
    meta_graph = tf.compat.v1.MetaGraphDef()
    meta_graph.ParseFromString(meta_file.read_bytes())

    nodes = meta_graph.graph_def.node
    if filter_substr:
        needle = filter_substr.lower()
        nodes = [n for n in nodes if needle in n.name.lower()]

    print("=" * 100)
    print(f"{model_name} | MetaGraphDef nodes ({len(nodes)} matched) in {meta_file}")
    print("=" * 100)

    for node in nodes:
        inputs_preview = ", ".join(node.input[:4])
        if len(node.input) > 4:
            inputs_preview += f", ... (+{len(node.input) - 4} more)"

        extra = ""
        if node.op == "Const" and "value" in node.attr:
            arr = tf.make_ndarray(node.attr["value"].tensor)
            if arr.size <= 8:
                extra = f" | value={arr.tolist()}"

        print(f"  {node.name:65s} | op={node.op:18s} | inputs=[{inputs_preview}]{extra}")
    print()

def parse_args() -> argparse.Namespace:
    """Configure and parse command-line flags for selecting target checkpoints and output detail.

    Returns:
        An argparse.Namespace containing:
            - model (str): One of "icf", "deepgaze2", or "both".
            - show_scalars (bool): Whether to print values of 0-D scalar variables.
    """
    parser = argparse.ArgumentParser(description="Inspect TensorFlow checkpoint variables for ICF and/or DeepGaze II.")
    parser.add_argument(
        "-m", "--model",
        choices=["icf", "deepgaze2", "both"], default="both",
        help="Which checkpoint to inspect: 'icf', 'deepgaze2', or 'both' (default: both).",
    )
    parser.add_argument(
        "--show-scalars", action="store_true",
        help="Also print values of scalar variables (such as alpha and sigma).",
    )
    parser.add_argument(
        "--inspect-meta", action="store_true",
        help="Also inspect computation graph nodes stored in the .meta MetaGraphDef file.",
    )
    parser.add_argument(
        "--meta-filter", type=str, default=None,
        help="Case-insensitive substring filter for .meta node names (e.g., 'saliency_map_0').",
    )

    return parser.parse_args()


def main() -> None:
    """Resolve CLI options and run checkpoint inspection for the selected model(s)."""
    args = parse_args()
    targets = ["icf", "deepgaze2"] if args.model == "both" else [args.model]

    # Expand "both" into an ordered list of registry keys; otherwise wrap the single choice.
    for key in targets:
        inspect_checkpoint(
            model_name=key.upper(),
            ckpt_path=CHECKPOINT_PATHS[key],
            show_scalars=args.show_scalars,
        )
        if args.inspect_meta:
            inspect_meta_graph(
                model_name=key.upper(),
                ckpt_path=CHECKPOINT_PATHS[key],
                filter_substr=args.meta_filter,
            )


if __name__ == "__main__":
    main()
