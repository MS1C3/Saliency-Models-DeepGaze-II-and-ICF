"""
Cross-validation split utilities for DeepGaze II on the MIT1003 dataset.

Provides the verified 10-fold partition (`seed=42`) used during DeepGaze II training
so evaluation and visualization pipelines can route every image strictly to its
held-out readout head without data leakage.
"""

import numpy as np
from boltons.iterutils import chunked

def get_mit1003_splits(n_stimuli: int = 1003) -> tuple[list[list[int]], dict[int, int]]:
    """Return (chunks, head_for_image) for DeepGaze II's verified MIT1003 10-fold split.

    Reconstructs the deterministic 10-fold partition (np.random.RandomState(seed=42))
    used when fine-tuning DeepGaze II's 10 readout heads on MIT1003, where head k was trained on all folds except chunks[k].

    Args:
        n_stimuli: Total number of stimuli in the dataset (defaults to 1003 for MIT1003).

    Returns:
        A tuple (chunks, head_for_image) where:
            - chunks: List of 10 index lists (chunks[0] through chunks[9]), each containing the held-out image indices for readout head k.
            - head_for_image: Dictionary mapping each image index img_idx (0..n_stimuli - 1) directly to
                the single readout head k (0..9) that held it out during training.
    """
    # Shuffle stimulus indices deterministically using the verified training seed
    rst = np.random.RandomState(seed=42)
    inds = list(range(n_stimuli))
    rst.shuffle(inds)

    # Partition shuffled indices into 10 nearly equal folds (9 folds of 101, 1 fold of 94).
    chunks = list(chunked(inds, size=int(np.ceil(n_stimuli / 10))))
    
    # Build a reverse lookup mapping every image index to its strictly held-out readout head.
    head_for_image = {img_idx: k for k, fold in enumerate(chunks) for img_idx in fold}
    return chunks, head_for_image