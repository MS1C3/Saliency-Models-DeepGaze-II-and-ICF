"""
This file is basically for the whole part that we actually train, which includes the readout network, blur, centre bias and softmax. DeepGaze II and ICF both use it. So I abstracted it to one big file here,
instead of putting them in each of them separately.

The only small differences in the two models are in these three numbers:
                                                    DeepGaze II    ICF
  #in_channels     numbers per location that go in   2560 (taken from VGG)     30 (intensity + contrast)
  #feature_repeat  how often a feature is repeated   8              1
  #cell_size       image pixels per grid cell        4              8

The steps here follow the graph that the authors released, because the paper text leaves some big and important details out:
the last layer has no ReLU and no bias, and the centre bias gets a learned weight alpha, so TODO we need to mention this in our report!.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

#This import wil come later as I now just assume in every method that I have made them yet (which I didn't yet, but going to do it later!)
from official import blur41, tf_avg_pool_same


def init_weights(weight):
    """Here I did a Glorot uniform, whcich basically means that we take random numbers between -limit and +limit. A layer therefore with more inputs gets smaller numbers."""
    n_out = weight.shape[0]
    n_in = weight.shape[1]
    limit = math.sqrt(6.0 / (n_in + n_out))
    with torch.no_grad():
        weight.uniform_(-limit, limit)


def repeat_and_crop(x, factor, height, width):
    """Turn every cell into a factor x factor block, then cut off what sticks out at the bottom and the right, so we get the right amount here."""
    x = x.repeat_interleave(factor, dim=2)
    x = x.repeat_interleave(factor, dim=3)
    return x[:, :, :height, :width]


def log_normalize(x):
    """Make the probabilities of every image sum to 1 and also x holds log probabilities: (B, 1, h, w)."""
    log_total = torch.logsumexp(x.flatten(1), dim=1)   # (B,)
    return x - log_total.view(-1, 1, 1, 1)


class Readout(nn.Module):
    """here are the four 1x1 convolutions of the readout whith: in_channels -> 16 -> 32 -> 2 -> 1.

    A 1x1 convolution is the same small network at every location. It can not look at the neighbours! Which is important
    because with this we can state that it NEVER learns new features as it cannot look to its neighbours.

    Learned numbers for the models are, DeepGaze II: 2560*16+16 + 16*32+32 + 32*2+2 + 2*1 = 41588
                                                ICF: 30*16+16 + 16*32+32 + 32*2+2 + 2*1 =  1108
    """

    def __init__(self, in_channels, feature_repeat):
        super().__init__()
        self.feature_repeat = feature_repeat
        # the name "convs" is also in our saved final.pt files, so it can not change here
        self.convs = nn.ModuleList([
            nn.Conv2d(in_channels, 16, kernel_size=1),
            nn.Conv2d(16, 32, kernel_size=1),
            nn.Conv2d(32, 2, kernel_size=1),
            nn.Conv2d(2, 1, kernel_size=1, bias=False),
        ])
        for conv in self.convs:
            init_weights(conv.weight)
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)
    #Very improtant method here, because here we go through the readout
    def forward(self, features, grid_height, grid_width):
        # Shapes for DeepGaze II and an image of 768 x 1024.
        x = self.convs[0](features)     # (B, 2560, 24, 32) -> (B, 16, 24, 32)
        # The authors repeat first and convolve after. The result is the same, because a 1x1 convolution treats
        # every copy the same way. This is faster: we repeat 16 channels instead of 2560, which is a big speedup for computing time, so I hope this is really factually correct, which I believe it is. TODO we need to check if it is the same better
        x = repeat_and_crop(x, self.feature_repeat, grid_height, grid_width)   # (B, 16, 192, 256)
        x = F.relu(x)
        x = self.convs[1](x)            # (B, 32, 192, 256)
        x = F.relu(x)
        x = self.convs[2](x)            # (B, 2, 192, 256)
        x = F.relu(x)
        x = self.convs[3](x)            # (B, 1, 192, 256)
        # No ReLU here. A ReLU would turn everything below 0 into 0, and then all those places look the same, which would be useless.
        return x


class SaliencyModel(nn.Module):
    """Features and centre bias in, log probability of every pixel out."""

    def __init__(self, in_channels, feature_repeat, cell_size):
        super().__init__()
        self.cell_size = cell_size
        self.readout = Readout(in_channels, feature_repeat)
        self.sigma = nn.Parameter(torch.tensor(5.0))   # width of the blur, in grid cells
        self.alpha = nn.Parameter(torch.tensor(1.0))   # weight of the centre bias

    def forward(self, features, log_centerbias):
        """log_centerbias: (B, H, W), full resolution. Returns log probabilities (B, H, W), in the natural log here."""
        height, width = log_centerbias.shape[1:]
        grid_height = math.ceil(height / self.cell_size)   # 768 / 4 = 192
        grid_width = math.ceil(width / self.cell_size)     # 1024 / 4 = 256

        # 1. First of all we do a one number per grid cell, which means how interesting is this location
        x = self.readout(features, grid_height, grid_width)   # (B, 1, 192, 256)

        # 2. Then second we do the blur, because people do not land exactly on a pixel, so we need to spread it out a bit.
        #    Faster: blur41 blurs vertically and then horizontally. That is 41 + 41 = 82 multiplications per
        #    cell instead of 41 * 41 = 1681, with the same result. no checking needed I am sure of this. But I'll put a TODO for review
        x = blur41(x, self.sigma)

        # 3. Then after we have that we add the centre bias, because as out paper stated: people look at the middle more often, whatever the image shows.
        #    And we all know that adding logs is multiplying probabilities, so we make use of that here. With alpha = 0.74, a cell that is 4 higher in the
        #    log centre bias gets exp(4 * 0.74) = 19 times more probability.
        small_centerbias = tf_avg_pool_same(log_centerbias[:, None], self.cell_size)   # (B, 1, 192, 256)
        x = x + self.alpha * small_centerbias

        # 4. Then our friend softmax here: all grid cells together sum to 1
        x = log_normalize(x)

        # 5. FINALLY, back to the full image. Every cell is copied to 4x4 = 16 pixels, so the sum becomes 16 (ICF: 64).
        #    That is why we always have to normalize again here, also when nothing is cropped though.
        x = repeat_and_crop(x, self.cell_size, height, width)   # (B, 1, 768, 1024)
        x = log_normalize(x)
        return x[:, 0]                                          # (B, 768, 1024)

#DO NOT TOUCH, this is where we put in the right amounts for every model. Only change parameter values for experiments or when one of the values is wrong
def make_model(model_type):
    if model_type == "icf":
        return SaliencyModel(in_channels=30, feature_repeat=1, cell_size=8)
    else:
        return SaliencyModel(in_channels=2560, feature_repeat=8, cell_size=4)
