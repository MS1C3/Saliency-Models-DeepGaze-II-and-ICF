"""
1st.
Download, extract, and cache the MIT1003 eye-tracking dataset via pysaliency.

This one-time setup script fetches the 1,003 natural stimuli and raw human fixation records from Judd et al. (2009),
runs the dataset's MATLAB/Octave extraction routine, and caches the processed dataset as HDF5 files under
datasets/MIT1003/ (stimuli.hdf5 and fixations.hdf5).

Prerequisites:
    - GNU Octave (or MATLAB) available on the system PATH so pysaliency can execute the legacy MIT1003 fixation-extraction scripts.
    - Required MATLAB statistical shims (`nanmedian`, `nanmean`, `nansum`, `nanvar`, `nanstd`) visible to Octave if running under GNU Octave.

Usage:
    python utilities/folds_helpers/prepare_mit1003.py
"""

from pathlib import Path
import numpy as np

# Compatibility shim for pysaliency under NumPy 2.0+ (where np.string_ was removed).
if not hasattr(np, "string_"):
    np.string_ = np.bytes_

import pysaliency

# Resolve repository root (`project_root/utilities/folds_helpers/` -> `parents[2]`)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

def main() -> None:
    """Download, extract, and cache the MIT1003 stimuli and fixations under datasets/MIT1003/."""

    dataset_dir = PROJECT_ROOT / "datasets"
    stimuli, fixations = pysaliency.get_mit1003(location=dataset_dir)
    print(f"MIT1003 ready and cached: {len(stimuli)} stimuli, {len(fixations.x)} fixations")


if __name__ == "__main__":
    main()