"""
This file is pure for preparing the datasets we use, namely MIT1003 and SALICON, and we also load the prepared version.
Pysaliency (the library of the author of the paper) will downloads the images and the fixations. Then we resize every image to
half size (paper) once and then save the result. Reading that back takes much less time than preparing it again (about 20 minutes), so we save it
otherwise it will take soooooo much longer than
I think is necessary so yeah.

A prepared dataset has these three files, so please check if they are there, otherwise we need to fix something:
  images_half.npy  (N, h*w*3) uint8: every half-size image as one long row
  meta.npz         sizes of the images, and x, y, image number and subject of every fixation
  info.json        name of the dataset and the file names of the images
"""
import json
import math
import os

import numpy as np
from PIL import Image

from config import save_json


class Dataset:
    """One prepared dataset. The fixations are sorted by the image: image i has number first[i] up to first[i + 1]..."""

    def __init__(self, folder):
        # mmap_mode="r": only read an image from disk when we ask for it
        self.images_half = np.load(os.path.join(folder, "images_half.npy"), mmap_mode="r")
        with open(os.path.join(folder, "info.json")) as f:
            self.image_ids = json.load(f)["image_ids"]

        meta = np.load(os.path.join(folder, "meta.npz"))
        self.half_shapes = meta["half_shapes"]   # (N, 2): height and width of the half-size images
        self.full_shapes = meta["full_shapes"]   # (N, 2): height and width of the full images

        # we make it musch faster: after sorting, the fixations of one image are one slice.
        # without this, it we would have to search through all fixations again for every image, which you can imagine would take ages.
        order = np.argsort(meta["fix_n"], kind="stable")
        self.fix_x = meta["fix_x"][order]        # in pixels of the full image
        self.fix_y = meta["fix_y"][order]
        self.fix_n = meta["fix_n"][order]        # image number of every fixation
        # For example, take this example: images with 3, 2 and 4 fixations give counts [3, 2, 4] and first [0, 3, 5, 9].
        self.counts = np.bincount(self.fix_n, minlength=len(self.full_shapes))
        self.first = np.concatenate([[0], np.cumsum(self.counts)])

    def __len__(self):
        return len(self.full_shapes)

    def image(self, i):
        """Half-size image i, with (h, w, 3) uint8."""
        height, width = self.half_shapes[i]
        return np.array(self.images_half[i]).reshape(height, width, 3)

    def fixation_pixels(self, i):
        """Position of every fixation of image i when the image is one long row.
        Take this example, width 1024 and a fixation at x = 10.7, y = 2.3 is pixel 2 * 1024 + 10 = 2058."""
        width = self.full_shapes[i][1]
        x = self.fix_x[self.first[i]:self.first[i + 1]]
        y = self.fix_y[self.first[i]:self.first[i + 1]]
        column = np.floor(x).astype(np.int64)
        row = np.floor(y).astype(np.int64)
        return row * width + column

    def normalized_fixations(self, image_indices):
        """All fixations of these images, as a fraction of the width (u) and the height (v).
        centerbias.py uses this, because images could potentially have different sizes."""
        keep = np.isin(self.fix_n, image_indices)
        n = self.fix_n[keep]
        u = self.fix_x[keep] / self.full_shapes[n, 1]
        v = self.fix_y[keep] / self.full_shapes[n, 0]
        return u, v, n


# here we start preparing it all

def half_size(image):
    """Average every 2x2 block of pixels: (768, 1024, 3) -> (384, 512, 3).
    With an odd size the last row or column has no partner, and we only average the pixels that just exist."""
    height, width = image.shape[:2]
    half_height = math.ceil(height / 2)
    half_width = math.ceil(width / 2)
    extra_rows = half_height * 2 - height   # 0 or 1
    extra_cols = half_width * 2 - width     # 0 or 1

    padded = np.pad(image.astype(np.float64), ((0, extra_rows), (0, extra_cols), (0, 0)))
    exists = np.pad(np.ones((height, width, 1)), ((0, extra_rows), (0, extra_cols), (0, 0)))
    # (384, 2, 512, 2, 3): axis 1 and 3 are the rows and the columns inside one block
    total = padded.reshape(half_height, 2, half_width, 2, 3).sum(axis=(1, 3))
    count = exists.reshape(half_height, 2, half_width, 2, 1).sum(axis=(1, 3))
    return np.round(total / count).astype(np.uint8)


def prepare(name, stimuli, fixations, folder):
    """Make the half-size images and we move the fixations to the new size, and save everything in the foldeeer."""
    image_ids = []
    full_shapes = []
    half_shapes = []
    rows = []
    fix_x = []
    fix_y = []
    fix_n = []
    fix_subject = []

    all_n = np.asarray(fixations.n)
    order = np.argsort(all_n, kind="stable")          # sort by image, as in Dataset
    first = np.searchsorted(all_n[order], np.arange(len(stimuli) + 1))

    for i in range(len(stimuli)):
        # load_stimulus does not keep the image in memory. stimuli[i] does: 10000 SALICON images are 9.2 GB.
        image = np.asarray(stimuli.load_stimulus(i))
        if image.ndim == 2:                           # for grey image, we also use the same values for R, G and B
            image = np.stack([image, image, image], axis=-1)
        image = image[:, :, :3].astype(np.uint8)
        old_height, old_width = image.shape[:2]

        if name == "MIT1003":
            # Sec. 3.4: all images become 1024x768 or 768x1024, so that is what we do heeeeere
            if old_width >= old_height:
                height, width = 768, 1024
            else:
                height, width = 1024, 768
        else:
            height, width = old_height, old_width     # SALICON images are already all 640x480, so that is nice for us
        if (old_height, old_width) != (height, width):
            resized = Image.fromarray(image).resize((width, height), Image.LANCZOS)
            image = np.asarray(resized)

        half = half_size(image)
        image_ids.append(os.path.basename(stimuli.filenames[i]))
        full_shapes.append((height, width))
        half_shapes.append(half.shape[:2])
        rows.append(half.reshape(-1))

        mine = order[first[i]:first[i + 1]]           # the fixations on this image
        x = np.asarray(fixations.x)[mine] * (width / old_width)
        y = np.asarray(fixations.y)[mine] * (height / old_height)
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        fix_x.append(x[inside])
        fix_y.append(y[inside])
        fix_n.append(np.full(inside.sum(), i))
        fix_subject.append(np.asarray(fixations.subjects)[mine][inside])

    os.makedirs(folder, exist_ok=True)
    np.save(os.path.join(folder, "images_half.npy"), np.stack(rows))
    np.savez(os.path.join(folder, "meta.npz"),
             half_shapes=np.array(half_shapes), full_shapes=np.array(full_shapes),
             fix_x=np.concatenate(fix_x), fix_y=np.concatenate(fix_y), fix_n=np.concatenate(fix_n),
             fix_subject=np.concatenate(fix_subject))   # training itself does not use the subjects, onmly the gold standard does to make that one
    # info.json comes last: if it exists, the other two files are complete
    save_json({"name": name, "image_ids": image_ids}, os.path.join(folder, "info.json"))


def load_dataset(data_dir, name):
    """name: "MIT1003" or "SALICON_train". Prepares the dataset when that was not done yet."""
    folder = os.path.join(data_dir, "prepared_for_training", name)
    if not os.path.exists(os.path.join(folder, "info.json")):
        import pysaliency   # only needed here: with prepared data you do not have to install it luckily!!!
        print("preparing " + name + ", this takes a while ...")
        if name == "MIT1003":
            stimuli, fixations = pysaliency.get_mit1003(location=data_dir)
        else:
            # Sec. 3.4: 10000 images, which were made with the mouse movements
            stimuli, fixations = pysaliency.get_SALICON_train(edition="2015", fixation_type="fixations",
                                                              location=data_dir)
        prepare(name, stimuli, fixations, folder)
    return Dataset(folder)
