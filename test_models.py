# Bring in PyTorch, the main tool box.
import torch

# Grab the three model blueprints (EarlyFusion, LateFusion, IntermediateFusion) from models.py.
# These are just templates or casings right now, not real models yet.
from models import EarlyFusion, LateFusion, IntermediateFusion

# Make fake test data: 4 pictures, each split into top and bottom slices.
# Each slice has 1 channel, 14 rows, and 28 columns (for example, 4 items * 1 channel * 14 rows * 28 cols).
top = torch.rand(4, 1, 14, 28)
bottom = torch.rand(4, 1, 14, 28)

# Loop through the three blueprints one by one, paired with a nickname ("Early", "Late", "Intermediate").
# Example: on pass 1, name is "Early" and model_class is EarlyFusion.
for name, model_class in [
    ("Early", EarlyFusion),
    ("Late", LateFusion),
    ("Intermediate", IntermediateFusion),
]:
    # Build one real model from the current blueprint.
    # This runs __init__ once, sets up the base wiring, and attaches layers onto that specific model (self).
    model = model_class()

    # Feed the top and bottom slices into the real model we just built.
    # This runs forward and gives back 10 category scores for each of the 4 pictures.
    output = model(top, bottom)

    # Count every single weight and bias inside this model.
    # model.parameters() grabs each tensor of weights/biases, and p.numel() counts how many numbers are inside it.
    # Example: a Linear(784, 128) weight block has 784 * 128 = 100,352 numbers.
    total = sum(p.numel() for p in model.parameters())

    # Print the blueprint nickname, the shape of the output scores, and the total weight count.
    print(name, "-> output shape:", output.shape, "| weights:", total)