"""

In this file we just simply do the 30 simple features of ICF, which corresponds I believe to (Sec. 3.2).

Then what is included in this one: For 3 colour channels and 5 blur sizes we compute:
  intensity = the blurred channel                        Basically tells => ("how bright is it around here"???)
  contrast  = the blurred square of (channel - intensity) Bascially tells => ("how much does it vary around here")
3 channels x (5 + 5) = 30 maps. So that is where that amount comes from!

The numbers come from the graph that the authors released. (The checkpoints)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SIGMAS = [5.0, 10.0, 20.0, 40.0, 80.0]   # in pixels of the half-size image
KERNEL_SIZE = 171
PAD = 85                                 # 171 // 2, so the output is as big as the input, which I hope makes sense
POOL_SIZE = 4

# The colour matrix. We compute x @ M, so the new channels are the COLUMNS of M, which was a bit weird for me
# Check: pure red (1, 0, 0) gives the first row, (0.401, -0.816, 0.417).
# The paper calls the channels luminance + 2 colours. That would be the rows, but the authors' graph uses the columns, so TODO: Check this
COLOR_MATRIX = [
    [0.40052664279937744, -0.8157415390014648, 0.4173058867454529],
    [-0.7275944948196411, -0.0063233100809156895, 0.685978353023529],
    [-0.5569422245025635, -0.5783820748329163, -0.5960617065429688],
]


def make_kernels():
    """Five Gaussian bell curves of 171 numbers, each sums to 1. Shape (5, 171)."""
    distance = torch.arange(KERNEL_SIZE, dtype=torch.float32) - PAD   # -85 ... 85
    kernels = []
    for sigma in SIGMAS:
        kernel = torch.exp(-(distance ** 2) / (2 * sigma ** 2))
        kernel = kernel / kernel.sum()
        kernels.append(kernel)
    return torch.stack(kernels)


def max_pool_same(x, size):
    """This is the max pooling (taking the max in a pool of numbers) that also keeps the last, incomplete block, like TensorFlow's 'SAME' padding (another type of padding, look it up if you want more detail).
    Example with size 4: a height of 151 gives ceil(151 / 4) = 38 blocks = 152 rows, so we add 1 row."""
    height, width = x.shape[2:]
    extra_rows = math.ceil(height / size) * size - height
    extra_cols = math.ceil(width / size) * size - width
    top = extra_rows // 2       # TensorFlow puts the smaller half first
    bottom = extra_rows - top
    left = extra_cols // 2
    right = extra_cols - left
    # -infinity can never be the maximum, so the padding never changes a value
    x = F.pad(x, (left, right, top, bottom), value=float("-inf"))
    return F.max_pool2d(x, size, size)


class IcfFeatures(nn.Module):
    """Input (B, h, w, 3): half-size RGB images, 0..255. Output (B, 30, ceil(h/4), ceil(w/4)), which is in float32.

    """

    def __init__(self):
        super().__init__()
        self.register_buffer("color_matrix", torch.tensor(COLOR_MATRIX))
        self.register_buffer("kernels", make_kernels())

    def blur(self, x):
        """Blur with the 5 kernels. Returns (N, 5, h, w): map 0 has sigma 5, map 1 has sigma 10, and so on we continue further.
        x is (N, 1, h, w),  blur this one map with every kernel.
        x is (N, 5, h, w), blur map 0 with kernel 0, map 1 with kernel 1, and so on yet again."""
        vertical_kernels = self.kernels.view(5, 1, KERNEL_SIZE, 1)
        horizontal_kernels = self.kernels.view(5, 1, 1, KERNEL_SIZE)
        # This is Faster: vertical and then horizontal is 171 + 171 = 342 multiplications per pixel
        # instead of 171 * 171 = 29241, which would result in the same result I believe, which might be another TODO to check :), but I am pretty sure.
        # "replicate": repeat the border pixels. groups=5, which means that every map only gets its own kernel.
        x = F.pad(x, (0, 0, PAD, PAD), mode="replicate")
        x = F.conv2d(x, vertical_kernels, groups=x.shape[1])   # from here we always have 5 maps
        x = F.pad(x, (PAD, PAD, 0, 0), mode="replicate")
        x = F.conv2d(x, horizontal_kernels, groups=5)
        return x

    @torch.no_grad()
    def forward(self, images):
        x = images.float()
        batch, height, width, _ = x.shape
        x = x / 256.0 - 0.5                 # about -0.5 ... 0.5
        x = x @ self.color_matrix           # (B, h, w, 3)
        x = x.permute(0, 3, 1, 2)           # (B, 3, h, w)
        x = x.reshape(batch * 3, 1, height, width)     # every colour channel apart

        intensity = self.blur(x)                       # (B*3, 5, h, w)
        contrast = self.blur((x - intensity) ** 2)     # (B*3, 5, h, w)

        maps = torch.cat([intensity, contrast], dim=1)   # (B*3, 10, h, w)
        maps = maps.view(batch, 30, height, width)
        return max_pool_same(maps, POOL_SIZE)            # (B, 30, 96, 128) for a 768 x 1024 image
