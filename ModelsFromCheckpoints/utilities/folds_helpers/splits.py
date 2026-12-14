"""
Cross-validation split utilities for DeepGaze II and ICF on the MIT1003 dataset.

Provides the verified 10-fold partition used during training so evaluation and
visualization pipelines can route every image strictly to its held-out readout
head without data leakage.
"""

import numpy as np
from boltons.iterutils import chunked

# Verified MIT1003 training split seeds per model (`None` = sequential random=False)
MODEL_SPLIT_SEEDS: dict[str, int | None] = {
    "deepgaze2": 42,
    "icf": 42,
}

def get_mit1003_splits(n_stimuli: int = 1003, model: str = "deepgaze2", seed: int | None = None) -> tuple[list[list[int]], dict[int, int]]:
    """Return (chunks, head_for_image) for a model's verified MIT1003 10-fold split.

    Reconstructs the deterministic 10-fold partition (np.random.RandomState(seed))
    used when training the 10 readout heads on MIT1003, where head k was trained
    on all folds except chunks[k].

    Args:
        n_stimuli: Total number of stimuli in the dataset (defaults to 1003 for MIT1003).
        model: Model identifier ("deepgaze2" or "icf"), used to look up the default
            verified training seed when `seed` is not explicitly provided.
        seed: Optional explicit random seed override. If None, uses MODEL_SPLIT_SEEDS[model].

    Returns:
        A tuple (chunks, head_for_image) where:
            - chunks: List of 10 index lists (chunks[0] through chunks[9]), each
              containing the held-out image indices for readout head k.
            - head_for_image: Dictionary mapping each image index img_idx (0..n_stimuli - 1)
              directly to the single readout head k (0..9) that held it out during training.
    """
    if model not in MODEL_SPLIT_SEEDS and seed is None:
        raise ValueError(f"Unknown model '{model}'. Expected one of {list(MODEL_SPLIT_SEEDS)}.")

    resolved_seed = MODEL_SPLIT_SEEDS[model] if seed is None else seed
    inds = list(range(n_stimuli))
    if resolved_seed is not None:
        rst = np.random.RandomState(seed=resolved_seed)
        rst.shuffle(inds)

    # Partition shuffled indices into 10 nearly equal folds (9 folds of 101, 1 fold of 94).
    chunks = list(chunked(inds, size=int(np.ceil(n_stimuli / 10))))

    # Build a reverse lookup mapping every image index to its strictly held-out readout head.
    head_for_image = {img_idx: k for k, fold in enumerate(chunks) for img_idx in fold}
    return chunks, head_for_image
