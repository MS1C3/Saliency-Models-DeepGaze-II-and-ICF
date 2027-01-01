"""
This is in my opinion the most diff. file, so don't hesitate to ask if something is not clear.
In this file we do the maximum likelihood training (Sec. 3.4): make the fixations of people as probable as possible.

Loss (Eq. 4) = the average of -log p(pixel) over all fixations.
You might think it is not really straigh forward to see a - in a maximization function, but it is that we want to minimize the log loss.
Basically in other words we can say: Our optimizer (SFO) can only minimize, so we just put a - in front of it. Making -log p as small as possible
is exactly the same as making log p as big as possible, so don't worry, we still do what the paper says.
Take this example to convince you maybe: p = 0.01 gives a loss of 4.6 and p = 0.1 gives 2.3, so a better prediction = a lower loss, which is what we want!
As an optimizer we simply use what they used: SFO. It wants unfortunately all learned numbers as one long vector, and the loss and gradient of one batch at a time, so we do it like that.
"""
import math
import os
import pickle
import time

import numpy as np
import torch

#Again those files were not yet merged, so just ignore those errors if you get them while reviewing this.
from config import save_json
from features import group_by_shape
from sfo import SFO

CHUNK_SIZE = 25        # These are the amount of images at once on the GPU. A batch of 100 images is done in 4 chunks, to save memory, as it gets hit quite quickly, which equals crashing oon google colab :(.


# This is the one long vector for SFO

def get_vector(model):
    pieces = []
    for parameter in model.parameters():
        pieces.append(parameter.detach().flatten())
    return torch.cat(pieces).double().cpu().numpy()


def get_gradient_vector(model):
    pieces = []
    for parameter in model.parameters():
        pieces.append(parameter.grad.flatten())
    return torch.cat(pieces).double().cpu().numpy()


def set_vector(model, vector):
    vector = torch.from_numpy(vector)
    start = 0
    with torch.no_grad():
        for parameter in model.parameters():
            end = start + parameter.numel()
            parameter.copy_(vector[start:end].view(parameter.shape))
            start = end


# this is all for the likelihood

class Likelihood:
    """How well does the model predict the fixations of these images?
    It keeps the model used, the images and their features together, because SFO only gives us a vector and a batch.
    leave_image_out=True just means here simply: for every image we use a centre bias without the fixations on that image itself.
    Otherwise the centre bias already contains the answer. We need this when the centre bias was made from the
    same images that we test on. With False, all images of one size share the same centre bias."""

    def __init__(self, model, dataset, image_indices, features, centerbias, leave_image_out=False):
        self.model = model
        self.dataset = dataset
        self.image_indices = image_indices
        self.features = features
        self.centerbias = centerbias
        self.leave_image_out = leave_image_out
        self.n_fixations = int(dataset.counts[image_indices].sum())

    def log_centerbias(self, image_indices):
        """The log centre bias for every image in the batch: (B, H, W). All images must have the same size heere."""
        shape = self.dataset.full_shapes[image_indices[0]]
        if not self.leave_image_out:
            log_centerbias = self.centerbias.log_density(shape)          # (H, W)
            return log_centerbias.expand(len(image_indices), -1, -1)     # the same one for all images

        log_centerbiases = []
        for i in image_indices:
            u, v, _ = self.dataset.normalized_fixations([i])   # the fixations that we leave out
            log_centerbiases.append(self.centerbias.log_density_leave_one_image_out(shape, u, v))
        return torch.stack(log_centerbiases)

    def log_likelihood(self, image_indices):
        """Basically the formula: Sum of log p over all fixations of these images. All images must have the same size again."""
        height, width = self.dataset.full_shapes[image_indices[0]]
        log_p = self.model(self.features.get(image_indices), self.log_centerbias(image_indices))   # (B, H, W)

        # Look up all fixations at once. We see the batch as one long row of B * H * W pixels:
        # so image 0 starts at 0, image 1 at H * W, image 2 at 2 * H * W and so on
        pixels = []
        for position in range(len(image_indices)):
            start_of_image = position * int(height) * int(width)
            pixels.append(start_of_image + self.dataset.fixation_pixels(image_indices[position]))
        pixels = torch.from_numpy(np.concatenate(pixels)).to(log_p.device)
        return log_p.reshape(-1)[pixels].sum()

    def loss_and_gradient(self, vector, batch):
        """SFO calls this function for every batch."""
        set_vector(self.model, vector)
        self.model.zero_grad()
        total = 0.0
        for start in range(0, len(batch), CHUNK_SIZE):
            chunk = batch[start:start + CHUNK_SIZE]
            for group in group_by_shape(self.dataset, chunk):
                log_likelihood = self.log_likelihood(group)
                # The minus sign: SFO makes the loss smaller, and we want the likelihood bigger.
                # We divide by ALL fixations, so the losses of all batches together are the loss of the total
                loss = -log_likelihood * (1.0 / self.n_fixations)
                loss.backward()   # adds to the gradient of the previous chunk
                total = total + float(log_likelihood.detach())
        return -total / self.n_fixations, get_gradient_vector(self.model)

    def score(self):
        """Average log likelihood in bits per fixation, compared to a model that gives every pixel the same probability.
        Higher is better. 0 = knows nothing. 1 = the fixated pixels are on average 2 times as probable, 2 = 4 times. You might remember this idea from the IG :)?"""
        total = 0.0
        with torch.no_grad():
            for start in range(0, len(self.image_indices), CHUNK_SIZE):
                chunk = self.image_indices[start:start + CHUNK_SIZE]
                for group in group_by_shape(self.dataset, chunk):
                    total = total + float(self.log_likelihood(group))

        # a uniform model gives every pixel log p = -log(number of pixels) so every pixel gives the same chance
        n_pixels = self.dataset.full_shapes[self.image_indices].prod(axis=1)
        counts = self.dataset.counts[self.image_indices]
        uniform_total = -(counts * np.log(n_pixels)).sum()
        return float((total - uniform_total) / self.n_fixations / math.log(2))


# This is for the training

def should_stop(scores, min_epochs, max_epochs):
    """This is just the stopping rule of Sec. 3.4. scores: the score of every finished epoch, higher is better."""
    if len(scores) >= max_epochs:
        return True
    if len(scores) < min_epochs or len(scores) < 8:   # the rule below looks 3 + 5 = 8 epochs back
        return False

    # stop if each of the last 3 epochs is worse than the epoch 5 before it
    # TODO we might want to extent the stopping rule if computation takes too long
    # I am most concerned about ICF, because since it has so little paramters, the chance is pretty high it will never really get stopped by this
    # Rule and just go straight to epoch 800
    # And let us say that that takes a long time, so we need to check this!
    number_of_worse_epochs = 0
    for i in range(3):
        score_now = scores[-1 - i]
        score_five_epochs_earlier = scores[-1 - i - 5]
        if score_now < score_five_epochs_earlier:
            number_of_worse_epochs = number_of_worse_epochs + 1
    return number_of_worse_epochs == 3


def make_batches(image_indices, batch_size, seed):
    """Shuffle them all once and cut it in pieces. Every epoch uses the same batches, because SFO remembers something for each one of them."""
    rng = np.random.RandomState(seed)
    shuffled = rng.permutation(image_indices)
    batches = []
    for start in range(0, len(shuffled), batch_size):
        batches.append(shuffled[start:start + batch_size])
    return batches


def train(model, train_data, validation_data, batch_size, out_dir, cfg):
    """We keep on training until should_stop, and leave the parameters of the best epoch in model.
    train_data and validation_data are Likelihood objects.
    We save everything after every epoch. If Colab stops or crashes for some reason, just run the same command again and it continues where it last finished an epoch completely."""
    os.makedirs(out_dir, exist_ok=True)
    state_path = os.path.join(out_dir, "train_state.pkl")
    final_path = os.path.join(out_dir, "final.pt")
    if os.path.exists(final_path):
        print(final_path + " already exists, nothing to do")
        load_trained(model, final_path)
        return

    if os.path.exists(state_path):
        with open(state_path, "rb") as f:
            state = pickle.load(f)
        optimizer = state["optimizer"]
        optimizer.f_df = train_data.loss_and_gradient
        scores = state["scores"]
        best_vector = state["best_vector"]
        np.random.set_state(state["random_state"])
        print("continue after epoch " + str(len(scores)))
    else:
        np.random.seed(cfg.seed)   # SFO uses numpy's random numbers
        batches = make_batches(train_data.image_indices, batch_size, cfg.seed)
        optimizer = SFO(train_data.loss_and_gradient, get_vector(model), batches, display=0)
        scores = []
        best_vector = get_vector(model)

    while not should_stop(scores, cfg.min_epochs, cfg.max_epochs):
        start_time = time.time()
        optimizer.optimize(num_passes=1)       # one epoch
        set_vector(model, optimizer.theta)
        score = validation_data.score()
        if not np.isfinite(score):
            raise FloatingPointError("the validation score is not a number")
        if len(scores) == 0 or score > max(scores):
            best_vector = get_vector(model)
        scores.append(score)
        seconds = time.time() - start_time
        print("epoch " + str(len(scores))
              + ": validation " + str(round(score, 4)) + " bit/fix"
              + ", sigma " + str(round(model.sigma.item(), 2))
              + ", alpha " + str(round(model.alpha.item(), 3))
              + " (" + str(round(seconds)) + " s)", flush=True)

        # the function holds the model and all images, so we take it out before saving it
        optimizer.f_df = None
        state = {"optimizer": optimizer, "scores": scores, "best_vector": best_vector,
                 "random_state": np.random.get_state()}
        # First we write a new file, then give it the real name. If we crash while writing, the old file is still good for us.
        with open(state_path + ".tmp", "wb") as f:
            pickle.dump(state, f)
        os.replace(state_path + ".tmp", state_path)
        optimizer.f_df = train_data.loss_and_gradient

    set_vector(model, best_vector)
    best_epoch = scores.index(max(scores)) + 1
    info = {"history": scores, "best_epoch": best_epoch, "best_score": max(scores), "n_epochs": len(scores)}
    save_json(info, os.path.join(out_dir, "history.json"))
    # Same trick as above. Half a final.pt would look like a finished model, and we could never continue, so that is why we need it.
    torch.save({"model": model.state_dict(), "best_epoch": best_epoch, "info": info}, final_path + ".tmp")
    os.replace(final_path + ".tmp", final_path)
    os.remove(state_path)   # only now: we do not need it any more, and it is big
    print("done: best epoch " + str(best_epoch) + " of " + str(len(scores))
          + ", validation " + str(round(max(scores), 4)) + " bit/fix")


def load_trained(model, path):
    """Put the weights of a final.pt in the model."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"])
