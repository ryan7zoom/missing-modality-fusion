# json lets me save my results into a file that I can read later.
import json

# statistics gives me mean (average) and stdev (spread) for a list of numbers.
import statistics

# Bring in PyTorch, the main tool box.
import torch

# Bring in my three model blueprints from models.py.
from models import EarlyFusion, LateFusion, IntermediateFusion

# Bring in my three functions from train.py.
from train import get_loaders, train_one_epoch, evaluate


# ---------- MY SETTINGS (all in one place) ----------

# The three models I compare. Each name is paired with its blueprint.
MODELS = {
    "Early": EarlyFusion,
    "Late": LateFusion,
    "Intermediate": IntermediateFusion,
}

# Three seeds = three separate runs with different random starting weights.
# Example: seed 0 and seed 1 give different starting weights, so different results.
SEEDS = [0, 1, 2]

# How often a picture loses one slice during testing.
# 0.0 = never, 0.25 = 1 in 4 pictures, 0.5 = half, 0.75 = 3 in 4, 1.0 = every picture.
MISSING_RATES = [0.0, 0.25, 0.5, 0.75, 1.0]

# How many full trips through the 60,000 training pictures.
EPOCHS = 3

# The learning rate: the size of each weight nudge. Same for every model, to keep it fair.
LEARNING_RATE = 0.001


# ---------- THE EXPERIMENT ----------

# I load the pictures once. Every model uses the same training and test pictures.
train_loader, test_loader = get_loaders()

# This dictionary will hold all my results.
# Final shape:
#   results["Early"]["0.5"] = [accuracy with seed 0, accuracy with seed 1, accuracy with seed 2]
# I use text keys like "0.5" because json files only allow text as keys.
results = {name: {str(rate): [] for rate in MISSING_RATES} for name in MODELS}

# This dictionary will hold how many weights each model has.
# I will write these in my README, so readers know the models have different sizes.
weight_counts = {}

# Go through the three models, one at a time.
for name, model_class in MODELS.items():

    # Go through the three seeds, one at a time.
    for seed in SEEDS:

        # I fix the random starting point for this run.
        # This controls the starting weights AND the shuffle order of the training pictures.
        # Same seed = same starting point, so the run can be repeated exactly.
        torch.manual_seed(seed)

        # I build a brand new model. Its weights are random, so it knows nothing yet.
        model = model_class()

        # I count every weight and bias in this model and remember the number.
        weight_counts[name] = sum(p.numel() for p in model.parameters())

        # I build a brand new optimizer for this model.
        # Every model gets the same optimizer type and learning rate, so the comparison is fair.
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

        # I train for 3 epochs, always with BOTH slices present.
        # My model never practices with a missing slice. That is Project 1.
        for epoch in range(EPOCHS):
            train_one_epoch(model, train_loader, optimizer)

        # Now I test this trained model at every missing rate.
        for rate in MISSING_RATES:

            # I pass the same seed to evaluate.
            # So at seed 0, Early, Late and Intermediate all lose slices
            # from the exact same test pictures.
            accuracy = evaluate(model, test_loader, missing_rate=rate, seed=seed)

            # I store this accuracy in my results.
            results[name][str(rate)].append(accuracy)

        # A progress line, so I know the program is still working.
        # Example: "Finished Early, seed 0. Accuracy with both slices: 0.8557"
        print("Finished", name, ", seed", seed, ". Accuracy with both slices:", results[name]["0.0"][-1])


# ---------- SAVE EVERYTHING ----------

# I put my results and my weight counts together in one dictionary.
saved = {"results": results, "weight_counts": weight_counts}

# I write it into a file called results.json in my project folder.
# indent=2 makes the file easy for a human to read.
with open("results.json", "w") as f:
    json.dump(saved, f, indent=2)

print("Saved results.json")


# ---------- PRINT A SUMMARY ----------

# For each model, I print the average accuracy and the spread at each missing rate.
# mean  = the average of my 3 seeds.
# stdev = the spread. A small spread means the 3 seeds agreed.
# Example: "0.5 : 0.62 +/- 0.01" means an average of 62%, and the seeds were close together.
for name in MODELS:
    print()
    print(name, "(weights:", weight_counts[name], ")")
    for rate in MISSING_RATES:
        values = results[name][str(rate)]
        print("  missing", rate, ":", round(statistics.mean(values), 4), "+/-", round(statistics.stdev(values), 4))