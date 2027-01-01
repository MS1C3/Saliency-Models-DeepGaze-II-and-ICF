"""
This file is just simply for the compute of the features of an image (which is the the input of the readout),
and keep what we need in memory, because we can't keep always everything in memory, because our GPU's hit a wall pretty quick.
Namely to be more precise for you guys:
SALICON: The insane 10000 images are way too many to keep all features (2560 x 15 x 20 numbers per image = 15 GB in float16).
         So we keep the images on the GPU and compute the features again in every step.
MIT1003: 1003 images fit. We compute the features once and keep them in RAM.
"""
import numpy as np
import torch

#Was not merged when writing this, but takes import from the icf file
from icf import IcfFeatures
from vgg import NormalizedVGG19   # from the folder "DeepGaze II", see train.py


def load_extractor(cfg, device):
    """The fixed network that makes the features. We never train it as you might know."""
    if cfg.model_type == "icf":
        extractor = IcfFeatures()
    else:
        # "official" = here it means the VGG weights of the authors. They are already normalized (every channel has mean 1).
        # The class uses the 5 layers of the paper by default: 5 x 512 = 2560 channels.
        extractor = NormalizedVGG19(source="official")
        extractor.load_official(cfg.vgg_weights)
    return extractor.to(device)


def group_by_shape(dataset, image_indices):
    """Here we put images with the same size together, because one batch can only hold one certain size.
    Faster: the GPU does 25 images at once much quicker than 25 times one image.
    take maybe this example here: images [4, 7, 9] where 7 is portrait -> [[4, 9], [7]]."""
    groups = {}
    for i in image_indices:
        shape = tuple(dataset.full_shapes[i])
        if shape not in groups:
            groups[shape] = []
        groups[shape].append(int(i))
    return list(groups.values())


class OnlineFeatures:
    """Here we compute the features every time we ask for them. Just for SALICON."""

    def __init__(self, dataset, extractor, model_type, device):
        self.dataset = dataset
        self.extractor = extractor
        self.model_type = model_type
        self.device = device
        # Faster again, with all images on the GPU and we do not copy images in every step
        self.images = torch.from_numpy(np.array(dataset.images_half)).to(device)

    def get(self, image_indices):
        """All images must have the same size. It returns (B, channels, h, w), in float32."""
        height, width = self.dataset.half_shapes[image_indices[0]]
        images = self.images[image_indices]                            # (B, h*w*3)
        images = images.view(len(image_indices), height, width, 3)

        if self.model_type == "deepgaze2" and self.device == "cuda":
            # We again make it faster here: float16 numbers take half the memory of float32, and the GPU computes with them faster
            with torch.autocast("cuda", dtype=torch.float16):
                features = self.extractor(images)
        else:
            # ICF must stay in float32: because its contrast maps are sooooo small squared numbers, like 0.001 * 0.001 = 0.000001.
            # float16 rounds numbers that small to garbage, which we cannot have.
            features = self.extractor(images)
        return features.float()


class FeaturesInMemory:
    """Compute the features of all images once and we keep them in RAM. This is for MIT1003.
    THis is way faster because: every image is used in 9 of the 10 folds (8 times train, 1 time validation), for at least 20 epochs.
    Without this, VGG would do the same work at least 180 times and sorry but that is just not smart. Size: 1003 x 2560 x 24 x 32 x 2 bytes = 3.9 GB"""

    def __init__(self, dataset, extractor, model_type, device):
        self.device = device
        if model_type == "icf":
            number_type = torch.float32   # see in the OnlineFeatures method def
        else:
            number_type = torch.float16

        online = OnlineFeatures(dataset, extractor, model_type, device)
        self.features = [None] * len(dataset)   # self.features[i] = (channels, h, w) of image i
        for group in group_by_shape(dataset, range(len(dataset))):
            for start in range(0, len(group), 8):
                images = group[start:start + 8]
                features = online.get(images).to(number_type).cpu()
                for position in range(len(images)):
                    # otherwise every image keeps the memory of its whole batch in use
                    self.features[images[position]] = features[position].clone()

    def get(self, image_indices):
        """All images must have the same size. Returns (B, channels, h, w), float32."""
        selected = []
        for i in image_indices:
            selected.append(self.features[i])
        return torch.stack(selected).to(self.device).float()
