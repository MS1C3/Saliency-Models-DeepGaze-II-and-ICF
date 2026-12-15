"""
Since we port the author's TensorFlow graph to PyTorch we ofcourse want to make sure that
the port is correct and successful. For this we compare teh results of our port to the original tensorflow directlt to see the difference
If the difference is negligible low ( <= 1e-3) than the port is succesful and we can proceed and be happy.
For this we have usage (from the project root):
    python ModelsFromCheckpoints/compare_tf_vs_pytorch.py deepgaze2 ModelsFromCheckpoints/checkpoints/DeepGazeII/DeepGazeII.ckpt ModelsFromCheckpoints/checkpoints/centerbias.npy
    python ModelsFromCheckpoints/compare_tf_vs_pytorch.py icf ModelsFromCheckpoints/checkpoints/ICF/ICF.ckpt ModelsFromCheckpoints/checkpoints/centerbias.npy
"""

import os
import sys
import tempfile

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import data

# We only import from official.py, we do not touch it, otherwise the proof is worthless ofcourse hahha.
from official import (
    OfficialDeepGazeII,
    OfficialICF,
    convert_dg2_tf_checkpoint,
    convert_icf_tf_checkpoint,
    centerbias_for_image,
    run_tf_model,
)

ResultsFolder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
BiggestDifferenceWeAccept = 1e-3


def BuildTheImagesWeTest():
    """We take three real photos plus two random ones. Odd sizes on purpose, as we have to doeal with padding and those padding bugs only show up there."""
    TheImagesWeTest = [data.astronaut(), data.coffee(), data.chelsea()]
    TheNamesOfTheImages = ["astronaut", "coffee", "chelsea"]

    RandomNumbers = np.random.RandomState(0)
    TheImagesWeTest.append(RandomNumbers.randint(0, 256, size=(201, 333, 3)).astype(np.uint8))
    TheNamesOfTheImages.append("random 201x333")
    TheImagesWeTest.append(RandomNumbers.randint(0, 256, size=(77, 50, 3)).astype(np.uint8))
    TheNamesOfTheImages.append("random 77x50")
    return TheImagesWeTest, TheNamesOfTheImages


def RunThePyTorchPort(ModelName, CheckpointPrefix, TheImagesWeTest, TheCenterBiases):
    """Here we convert the TF checkpoint to PyTorch (so the converter is tested too) and then we predict every image."""
    ConvertedFile = os.path.join(tempfile.gettempdir(), ModelName + "_compare.pt")
    if ModelName == "deepgaze2":
        convert_dg2_tf_checkpoint(CheckpointPrefix, ConvertedFile)
        ThePyTorchModel = OfficialDeepGazeII.load(ConvertedFile)
    else:
        convert_icf_tf_checkpoint(CheckpointPrefix, ConvertedFile)
        ThePyTorchModel = OfficialICF.load(ConvertedFile)

    ThePyTorchResults = []
    for OneImage, OneCenterBias in zip(TheImagesWeTest, TheCenterBiases):
        ThePyTorchResults.append(ThePyTorchModel.predict(OneImage, OneCenterBias))
    return ThePyTorchResults


def SaveThePicture(ModelName, TheImage, LogDensityTensorFlow, LogDensityPyTorch):
    """we ofcourse want to visualize the difference so we show the Image, TF density, PyTorch density, difference in log p and also with a colorbar."""
    os.makedirs(ResultsFolder, exist_ok=True)
    TheDifference = np.abs(LogDensityPyTorch - LogDensityTensorFlow)

    Figure, TheAxes = plt.subplots(1, 4, figsize=(20, 5), constrained_layout=True)
    TheAxes[0].imshow(TheImage)
    TheAxes[0].set_title("Image (astronaut)")
    TheAxes[1].imshow(np.exp(LogDensityTensorFlow), cmap="viridis")
    TheAxes[1].set_title("TensorFlow density")
    TheAxes[2].imshow(np.exp(LogDensityPyTorch), cmap="viridis")
    TheAxes[2].set_title("PyTorch density")
    TheDifferencePicture = TheAxes[3].imshow(TheDifference, cmap="magma")
    TheAxes[3].set_title("|difference in log p|")
    Figure.colorbar(TheDifferencePicture, ax=TheAxes[3])
    for OneAxis in TheAxes:
        OneAxis.axis("off")

    PicturePath = os.path.join(ResultsFolder, ModelName + "_difference.png")
    Figure.savefig(PicturePath, dpi=110)
    plt.close(Figure)
    print("Saved the picture to " + PicturePath)


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in ["deepgaze2", "icf"]:
        print("Usage: python compare_tf_vs_pytorch.py deepgaze2|icf <checkpoint prefix> <centerbias.npy>")
        sys.exit(1)
    ModelName = sys.argv[1]
    CheckpointPrefix = sys.argv[2]
    CenterBiasPath = sys.argv[3]

    TheImagesWeTest, TheNamesOfTheImages = BuildTheImagesWeTest()

    # The centre bias has to be rescaled to every image size, same recipe the authors use.
    TheCenterBiases = []
    for OneImage in TheImagesWeTest:
        TheCenterBiases.append(centerbias_for_image(CenterBiasPath, OneImage.shape[:2]))

    # So now here we can finally run the same images through the original TF graph (official.py already knows how)
    # and then also through our PyTorch port.
    print("Running TensorFlow...")
    TheTensorFlowResults = run_tf_model(CheckpointPrefix, TheImagesWeTest, TheCenterBiases)
    print("Running PyTorch...")
    ThePyTorchResults = RunThePyTorchPort(ModelName, CheckpointPrefix, TheImagesWeTest, TheCenterBiases)

    WorstDifference = 0.0
    for Index in range(len(TheImagesWeTest)):
        BiggestDifference = np.max(np.abs(ThePyTorchResults[Index] - TheTensorFlowResults[Index]))
        # L1 (the total difference between the two models in probab.) is measured on the real densities (exp of the log densities), so 0 means identical.
        L1Distance = np.sum(np.abs(np.exp(ThePyTorchResults[Index]) - np.exp(TheTensorFlowResults[Index])))
        print(TheNamesOfTheImages[Index] + " | shape " + str(TheImagesWeTest[Index].shape)
              + " | biggest |difference in log p| " + str(BiggestDifference)
              + " | L1 " + str(L1Distance))
        if BiggestDifference > WorstDifference:
            WorstDifference = BiggestDifference

    SaveThePicture(ModelName, TheImagesWeTest[0], TheTensorFlowResults[0], ThePyTorchResults[0])

    print("Worst difference over all images: " + str(WorstDifference))
    if WorstDifference < BiggestDifferenceWeAccept:
        print("MATCH and success JEEEJ => (below " + str(BiggestDifferenceWeAccept) + ")")
    else:
        print("FAIL so SAD => (not below " + str(BiggestDifferenceWeAccept) + ")")
        sys.exit(1)


if __name__ == "__main__":
    main()
