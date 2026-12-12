# Bring in PyTorch, the main tool box.
import torch

# Bring in my Early fusion model blueprint from models.py.
from models import EarlyFusion

# Bring in three functions I wrote in train.py:
# get_loaders     = gives me the training pictures and the test pictures.
# train_one_epoch = trains my model for one full round.
# evaluate        = measures my model's accuracy on the test pictures.
from train import get_loaders, train_one_epoch, evaluate

# My model's weights start as random numbers.
# torch.manual_seed(0) fixes those random numbers to a starting point.
# Example: with seed 0, I get the SAME starting weights every time I run this file.
# With seed 1, I would get different starting weights.
# Why: so my result is repeatable and I can trust it.
torch.manual_seed(0)

# I get my two loaders.
# train_loader hands me the 60,000 training pictures, 128 at a time.
# test_loader hands me the 10,000 test pictures, 128 at a time.
train_loader, test_loader = get_loaders()

# I build one real model from the EarlyFusion blueprint.
# This runs __init__, which creates all the layers.
# Its weights are random right now, so it is only guessing.
model = EarlyFusion()

# I build my optimizer, the tool that nudges my weights.
# model.parameters() hands the optimizer every weight and bias inside my model.
# lr=0.001 is the learning rate, the size of each nudge.
# Adam is a popular optimizer. It is a smarter version of "new weight = old weight - lr * gradient".
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Before any training, I measure accuracy once.
# My model has 10 categories and random weights, so it is guessing.
# Guessing among 10 categories is right about 1 time in 10.
# So I expect about 0.10 (10%).
print("Before training:", evaluate(model, test_loader))

# I train for 3 epochs.
# range(3) gives me 0, 1, 2, so the loop runs 3 times.
# One epoch = one full trip through all 60,000 training pictures.
for epoch in range(3):

    # One full round of practice (guess, measure mistake, gradients, nudge weights).
    train_one_epoch(model, train_loader, optimizer)

    # After this epoch, I measure accuracy on the 10,000 test pictures.
    # missing_rate=0.0 means no slice is blanked. Both slices are present.
    accuracy = evaluate(model, test_loader, missing_rate=0.0)

    # epoch starts at 0, so I print epoch + 1 to show 1, 2, 3.
    # epoch plus one to start counting from 1 instead of 0.
    # colon used as a separator here unlike previous section
    # accuracy is going to be our number
    print("After epoch", epoch + 1, ":", accuracy)

# Now the real question of my experiment: what if a slice is missing?
# missing_rate=1.0 means EVERY test picture loses exactly one slice.
# Each picture loses its top or its bottom (50/50).
# My model was trained with both slices, so I expect the accuracy to drop.
print("Every picture missing one slice:", evaluate(model, test_loader, missing_rate=1.0))