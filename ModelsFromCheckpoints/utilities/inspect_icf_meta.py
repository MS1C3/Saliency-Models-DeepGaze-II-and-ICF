"""
Inspect `downscale/` and `image` input ops in `checkpoints/ICF/ICF.ckpt.meta`.
"""

from pathlib import Path
import tensorflow as tf

tf.compat.v1.disable_eager_execution()


def main() -> None:
    meta_path = Path("checkpoints/ICF/ICF.ckpt.meta").resolve()
    g = tf.Graph()
    with g.as_default():
        tf.compat.v1.train.import_meta_graph(str(meta_path), clear_devices=True)
        for op in g.get_operations():
            if "downscale" in op.name or op.name == "image":
                attrs = {
                    k: op.get_attr(k)
                    for k in ("ksize", "strides", "padding")
                    if k in op.node_def.attr
                }
                print(op.name, op.type, [t.name for t in op.inputs], attrs)


if __name__ == "__main__":
    main()