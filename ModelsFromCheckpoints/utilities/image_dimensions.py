from collections import Counter
from pathlib import Path
from PIL import Image

# Script is inside `checkers/`, and `datasets/` is one level up at the project root
project_root = Path(__file__).resolve().parent.parent.parent
stimuli_dir = project_root / "datasets/MIT1003/stimuli"
exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

sizes = Counter()
for img_path in sorted(stimuli_dir.rglob("*")):
    if img_path.suffix.lower() in exts:
        with Image.open(img_path) as im:
            W, H = im.size  # PIL returns (W, H) -> swap to (H, W)
            sizes[(H, W)] += 1

print(f"Total images: {sum(sizes.values())} | Unique (H, W) sizes: {len(sizes)}\n")
for (H, W), count in sizes.most_common():
    print(f"({H}, {W}) : {count} images")
