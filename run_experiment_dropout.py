# json lets me save my results into a file that I can read later.
import json

# statistics gives me mean (average) and stdev (spread) for a list of numbers.
import statistics

# Bring in PyTorch, the main tool box.
import torch

# Bring in my three model blueprints from models.py.
from models import EarlyFusion, LateFusion, IntermediateFusion

# Bring in my three functions from train.py.
# train_one_epoch now takes one extra optional argument: modality_dropout.
from train import get_loaders, train_one_epoch, evaluate


# ---------- MY SETTINGS (all in one place) ----------
#
# Everything here is the SAME as run_experiment.py on purpose.
# Only one thing changes: DROPOUT_RATE below.
# Same models, same seeds, same epochs, same learning rate, same test pictures.
# That is what makes the before/after comparison fair.

# The three models I compare. Each name is paired with its blueprint.
MODELS = {
    "Early": EarlyFusion,
    "Late": LateFusion,
    "Intermediate": IntermediateFusion,
}

# Three seeds = three separate runs with different random starting weights.
SEEDS = [0, 1, 2]

# How often a picture loses one slice during TESTING.
MISSING_RATES = [0.0, 0.25, 0.5, 0.75, 1.0]

# How many full trips through the 60,000 training pictures.
EPOCHS = 3

# The learning rate: the size of each weight nudge.
LEARNING_RATE = 0.001


# THE ONE NEW SETTING.
# How often a picture loses one slice during TRAINING.
# 0.3 means about 3 pictures out of every 10.
# Project 1 used 0.0 (never). This is Project 2.
# I chose 0.3 before running, not after seeing the results.
DROPOUT_RATE = 0.3


# ---------- THE EXPERIMENT ----------

# I load the pictures once. Every model uses the same training and test pictures.
train_loader, test_loader = get_loaders()

# This dictionary will hold all my results.
# Same shape as before:
#   results["Early"]["0.5"] = [accuracy with seed 0, seed 1, seed 2]
results = {name: {str(rate): [] for rate in MISSING_RATES} for name in MODELS}

# How many weights each model has.
weight_counts = {}

# Go through the three models, one at a time.
for name, model_class in MODELS.items():

    # Go through the three seeds, one at a time.
    for seed in SEEDS:

        # I fix the random starting point for this run.
        # This now controls THREE things:
        #   1. the starting weights,
        #   2. the shuffle order of the training pictures,
        #   3. which training pictures lose a slice (the new dropout coin flips).
        # So the whole run can be repeated exactly.
        torch.manual_seed(seed)

        # I build a brand new model with random weights.
        model = model_class()

        # I count every weight and bias in this model.
        weight_counts[name] = sum(p.numel() for p in model.parameters())

        # Same optimizer type and learning rate as Project 1, for fairness.
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

        # I train for 3 epochs.
        # THIS is the only line that differs from run_experiment.py:
        # I now pass modality_dropout=DROPOUT_RATE.
        # So during training, about 30% of pictures lose one slice.
        for epoch in range(EPOCHS):
            train_one_epoch(model, train_loader, optimizer, modality_dropout=DROPOUT_RATE)

        # I test this trained model at every missing rate.
        # Testing is done with NO dropout from training.
        # The only hidden slices at test time are the ones missing_rate creates,
        # exactly as in Project 1. So the two experiments are measured the same way.
        for rate in MISSING_RATES:
            accuracy = evaluate(model, test_loader, missing_rate=rate, seed=seed)
            results[name][str(rate)].append(accuracy)

        # A progress line, so I know the program is still working.
        print("Finished", name, ", seed", seed, ". Accuracy with both slices:", results[name]["0.0"][-1])


# ---------- SAVE EVERYTHING ----------
#
# A DIFFERENT file name on purpose.
# If I saved to "results.json" I would erase Project 1, and I could never
# draw a before/after chart again. Two experiments, two files.
saved = {"results": results, "weight_counts": weight_counts, "dropout_rate": DROPOUT_RATE}

with open("results_dropout.json", "w") as f:
    json.dump(saved, f, indent=2)

print("Saved results_dropout.json")


# ---------- PRINT A SUMMARY ----------

for name in MODELS:
    print()
    print(name, "(weights:", weight_counts[name], ")")
    for rate in MISSING_RATES:
        values = results[name][str(rate)]
        print(
            "  missing", rate, ":",
            round(statistics.mean(values), 4), "+/-", round(statistics.stdev(values), 4),
        )
