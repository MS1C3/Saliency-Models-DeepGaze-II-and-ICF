"""
This is just the file where we do  the 10 folds of the MIT1003
that we use and is talked about in Sec. 3.4: "the images from the dataset are randomly split into 10 parts of equal size".

So we have basically In fold k:
  test       = part k
  validation = part k + 1 (fold 9 uses part 0)
  train      = the other 8 parts
This way we ensure that every image is a test image exactly once. We split images, AND not fixations: all 15 people who looked at an image
stay together. Otherwise you can maybe already feel it: the model would be tested on images that it already knows, WHICH IS NEVER ALLOWED HERE.
"""
import numpy as np


def make_parts(n_images, seed):
    """Divide the image numbers 0 ... up to n_images in 1 in 10 random parts. The same seed will always gives the same random parts, so we should use them for reproducibility, but which
    seed was not specified in the paper or I have missed something while reading.
    1003 images do not divide by 10, so 3 parts get 101 images and 7 parts get 100."""
    rng = np.random.RandomState(seed)
    shuffled = rng.permutation(n_images)
    parts = []
    for part in np.array_split(shuffled, 10):
        parts.append(np.sort(part))
    return parts


def split_fold(parts, k):
    """This returns the image numbers for the train, validation and test of fold k."""
    validation_part = (k + 1) % len(parts)
    train = []
    for j in range(len(parts)):
        if j != k and j != validation_part:
            train.append(parts[j])
    return np.sort(np.concatenate(train)), parts[validation_part], parts[k]
