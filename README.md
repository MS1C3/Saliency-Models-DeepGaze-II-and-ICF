# Saliency-Models-DeepGaze-II-and-ICF
Reproduction of Kümmerer’s 2017 paper (*"Understanding Low- and High-Level Contributions to Fixation Prediction"*).

Below are the step-by-step instructions on how to use it. Consult LLMs in case of errors.

---

# 1. `ModelsFromCheckpoints` Folder

## 1.1. Environment Setup
Create a Python virtual environment, activate it, and install all dependencies from `requirements.txt`. Run in the terminal:

```bash
# 1. Create a virtual environment
python -m venv .venv
# or
py -m venv .venv

# 2. Activate env
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

## 1.2. Pretrained Checkpoints & Conversion (.ckpt → .pt)
The official pretrained DeepGaze II and ICF weights were originally released as TensorFlow checkpoints (`.ckpt`) and must be converted into standalone PyTorch checkpoints (`.pt`) before running evaluation:

**Download the Checkpoints:** Download the [`checkpoints` folder from Google Drive](https://drive.google.com/drive/folders/1FFCcfwAOQGmIwhKUN6U24r3MS9egE-jj) and place with the following structure:

```text
Saliency-Models-DeepGaze-II-and-ICF/
└── ModelsFromCheckpoints/
    └── checkpoints/
        ├── DeepGazeII/
        │   ├── deepgaze2_official.pt
        │   ├── DeepGazeII.ckpt.data-00000-of-00001
        │   ├── DeepGazeII.ckpt.index
        │   └── DeepGazeII.ckpt.meta
        ├── ICF/
        │   ├── icf_official.pt
        │   ├── ICF.ckpt.data-00000-of-00001
        │   ├── ICF.ckpt.index
        │   └── ICF.ckpt.meta
        ├── metrics/
        │   ├── mit1003_fold_cb_params.json
        │   └── mit1003_gold_foldcb.json
        └── centerbias.npy
```

**(Optional) Convert Checkpoints to PyTorch (`.pt`):** If `deepgaze2_official.pt` and/or `icf_official.pt` are not found in the downloaded folder. Run the conversion utilities in your terminal from the project **root** directory to export standalone PyTorch weight files (`deepgaze2_official.pt` and `icf_official.pt`).

If TensorFlow is not installed:
```bash
pip install tensorflow>=2.15.0
```

Convert DeepGaze II
```bash
python -c "import sys; sys.path.append('ModelsFromCheckpoints'); from official import convert_dg2_tf_checkpoint; convert_dg2_tf_checkpoint('ModelsFromCheckpoints/checkpoints/DeepGazeII/DeepGazeII.ckpt', 'ModelsFromCheckpoints/checkpoints/DeepGazeII/deepgaze2_official.pt')"
```

Convert ICF
```bash
python -c "import sys; sys.path.append('ModelsFromCheckpoints'); from official import convert_icf_tf_checkpoint; convert_icf_tf_checkpoint('ModelsFromCheckpoints/checkpoints/ICF/ICF.ckpt', 'ModelsFromCheckpoints/checkpoints/ICF/icf_official.pt')"
```

## 1.3. Dataset Preparation (MIT1003)
Option 1 (faster): Download the [`datasets` folder from Google Drive](https://drive.google.com/drive/folders/1bM7v7aLv0S_uxfdw7bfY04kwHY0YJHD-?dmr=1&ec=wgc-drive-hero-goto) and place it with the following structure:

```text
Saliency-Models-DeepGaze-II-and-ICF/
└── datasets/
    └── MIT1003/
        ├── stimuli/
        │   ├── *.jpeg (all MIT1003 images here)
        ├── fixations.hdf5
        └── stimuli.hdf5
```

Option 2 (slower): Download and preprocess the MIT1003 stimuli and fixation maps. Run in the terminal:

```bash
python prepare_mit1003.py
```

Prerequisite: Requires a working Octave installation (used by pysaliency to extract .mat fixation files).

Cross-Validation Folds: The evaluation pipeline uses a deterministic 10-fold cross-validation split with `seed=42`. You do **not** need to run `ModelsFromCheckpoints/utilities/folds_helpers/compute_head_scores.py` and `ModelsFromCheckpoints/utilities/folds_helpers/verify_mit1003_folds.py` manually unless you want to inspect or re-verify the split.

## 1.4. Model Evaluation
Evaluate saliency metrics (IG, LL, AUC, sAUC, NSS, and IGE%) across all 1,003 MIT1003 images.

If an NVIDIA GPU is available, install the appropriate version of torchvision for faster computation:
```bash
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Run in the terminal from the project **root** directory to evaluate the models:

```bash
# Evaluate DeepGaze II only
python ModelsFromCheckpoints/eval_mit1003.py --model deepgaze2

# Evaluate ICF only
python ModelsFromCheckpoints/eval_mit1003.py --model icf

# Evaluate both models
python ModelsFromCheckpoints/eval_mit1003.py --model both
```

## 1.5. Results & Metrics
All computed summary and per-image evaluation metrics are saved inside the `ModelsFromCheckpoints/results/` folder:

**DeepGaze II** evaluation metrics and summary:
- `ModelsFromCheckpoints/results/mit1003_dg2_eval.json`
- `ModelsFromCheckpoints/results/mit1003_dg2_summary.txt`

**ICF** evaluation metrics and summary:
- `ModelsFromCheckpoints/results/mit1003_icf_eval.json`
- `ModelsFromCheckpoints/results/mit1003_icf_summary.txt`

## 1.6. Reproducing Figure 8
![Figure 8: Performances of DeepGaze II and ICF on MIT1003](ModelsFromCheckpoints/results/figure_8_recreation.png)

1.6.1. **Generate Interactable Figure 8:** Once both JSON evaluation files exist in `ModelsFromCheckpoints/results/`, generate the per-image **Information Gain (IG)** comparison plot (Figure 8). Run in the terminal:

```bash
python ModelsFromCheckpoints/reproduce_fig8.py
```

This reads per-image IG values from `ModelsFromCheckpoints/results/mit1003_dg2_eval.json` and `ModelsFromCheckpoints/results/mit1003_icf_eval.json`.
Dynamically counts the number of images where DeepGaze II > ICF vs. ICF > DeepGaze II and computes dataset means.

A window containing a plot will show up, enabling zooming and moving the plot. Hovering over a point shows the Image ID and IG for both DeepGazeII and ICF.

1.6.2. **Saved figure location:** `ModelsFromCheckpoints/results/figure_8_recreation.png`.

## 1.7. Image Verification
To see per image what humans, DeepGaze II and ICF actually looked at, please run the following command: <br> Run `python ModelsFromCheckpoints/visualize_mit1003.py` from the root, and it makes an `Image verification` folder with one picture per image (`ImageID_N.png`, same ID as Figure 8). Takes a while, 1003 images!
It will also output the best 10 performing images for both DeepGaze II wins and ICF wins. 

## 1.8. TensorFlow vs PyTorch Check
To check that our PyTorch ports give the same output as the authors' original TensorFlow checkpoints (needs `tensorflow` and `scikit-image`), run from the root:
```bash
python ModelsFromCheckpoints/compare_tf_vs_pytorch.py deepgaze2 ModelsFromCheckpoints/checkpoints/DeepGazeII/DeepGazeII.ckpt ModelsFromCheckpoints/checkpoints/centerbias.npy
python ModelsFromCheckpoints/compare_tf_vs_pytorch.py icf ModelsFromCheckpoints/checkpoints/ICF/ICF.ckpt ModelsFromCheckpoints/checkpoints/centerbias.npy
```
It prints the biggest difference in log p per image (below 1e-3 = `MATCH`, otherwise `FAIL`) and saves `ModelsFromCheckpoints/results/<model>_difference.png`. Earlier results: DeepGaze II 1.6e-5, ICF 1.7e-5, and with a transposed ICF colour matrix it gave 5.6, so the test can really fail.

To see per image what humans, DeepGaze II and ICF actually looked at please do the following command: <br> Run `python ModelsFromCheckpoints/visualize_mit1003.py` from the root and it makes an `Image verification` folder with one picture per image (`ImageID_N.png`, same ID as Figure 8). Takes a while, 1003 images!
The 10 biggest wins per model are already in the `Highest difference` folder (made with `--highest 10`), so you can look at them straight away.

---

# 2. `ModelsFromScratch` Folder
N.A.
