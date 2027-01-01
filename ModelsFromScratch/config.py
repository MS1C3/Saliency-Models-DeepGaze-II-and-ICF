"""
This file is just for all the settings of the training.
I want this to be in one file only, because then it is so much easier to test different things.
Please say it if you don't agree. So this file is quite straight forward, as it is just a pure settings
file where we put in all the values we want to have during training.
Let me know if there is still something not clear though!

"""
import json
import os
from dataclasses import asdict, dataclass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class Config:
    # "deepgaze2" = readout on 2560 VGG-19 features (which is in the Sec. 3.1)
    # "icf"       = uses the exact same readout on 30 intensity and contrast features (which is in the Sec. 3.2)
    model_type: str = "deepgaze2"

    # These are just the paths, where we can put them in drive. Needed for google colab and to share easily
    # the raw datasets, and the prepared versions of them
    data_dir: str = os.path.join(PROJECT_ROOT, "datasets")
    # everything this training run produces. Use a new folder for every run.
    run_dir: str = os.path.join(PROJECT_ROOT, "runs", "deepgaze2_paper")
    # the converted checkpoint of the authors. We only take the VGG weights out of it. ICF does not need it.
    vgg_weights: str = os.path.join(PROJECT_ROOT, "ModelsFromCheckpoints", "checkpoints", "DeepGazeII",
                                    "deepgaze2_official.pt")

    # These are the training variables.
    seed: int = 1234                # not in the paper this one, so yeah I know not really creative
    fold_seed: int = 55             # Also not in paper, so took my favorite number
    pretrain_batch_size: int = 100  # Sec. 3.4: We take the same 100 SALICON images per mini-batch (exact distr. we don't know. We have to say that)
    finetune_batch_size: int = 10   # Sec. 3.4: 10 MIT1003 images per mini-batch
    min_epochs: int = 20            # Sec. 3.4 minimal amounts of epochs for each model
    max_epochs: int = 800           # Sec. 3.4 max amount (ICF may get close to this)

    # This is the one for the centre bias
    # This was not in the paper. So we try every combination and keep the best one, by using training images only.
    # The bandwidth is in defenition here a fraction of the image size: 0.03 on a width of 1024 pixels is about 31 pixels.
    bandwidths: tuple = (0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.13)
    epsilons: tuple = (1e-6, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2)


def save_json(data, path):
    """First we write a new file, then give it the real name we want.
    If we crash while writing, we never end up with half a file under the real name, which is for safety and corectness."""
    with open(path + ".tmp", "w") as f:
        json.dump(data, f, indent=1)
    os.replace(path + ".tmp", path)


def save_config(cfg):
    """Here we write the settings to config.json in the run folder.
    If there already is a config.json with other settings we stop. Otherwise you would change a setting,
    keep the same folder, and continue an old run without noticing. Only the paths themselves may change."""
    path = os.path.join(cfg.run_dir, "config.json")
    settings = asdict(cfg)
    settings["bandwidths"] = list(cfg.bandwidths)   # json has no tuples
    settings["epsilons"] = list(cfg.epsilons)

    if os.path.exists(path):
        with open(path) as f:
            old_settings = json.load(f)
        for name in settings:
            if name in ["data_dir", "run_dir", "vgg_weights"]:
                continue
            if old_settings.get(name) != settings[name]:
                raise ValueError(f"{path} has {name} = {old_settings.get(name)}, but now you ask for "
                                 f"{settings[name]}. Use a new --run name.")

    os.makedirs(cfg.run_dir, exist_ok=True)
    save_json(settings, path)
