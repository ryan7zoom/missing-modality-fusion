# Bring in PyTorch, the main tool box.
import torch

# Bring in "nn", the part of PyTorch that has layers (Flatten, Linear, ReLU, Sequential).
# nn lets a python class categorize itself as part of PyTorch.
import torch.nn as nn


# EarlyFusion is the blueprint or casing of the box for our model.
# We are only writing the template here, so no actual named model (like dog or donkey) exists yet.
class EarlyFusion(nn.Module):

    # __init__ runs ONCE when a real model gets built from this blueprint.
    # "self" is the inside placeholder pointing to that one specific model being built.
    def __init__(self):
        # Adds the bare minimum basic wiring from nn.Module onto "self"
        # so "self" can hold PyTorch layers and weights without crashing.
        super().__init__()

        # Attach the step by step layer chain onto "self" under the name "self.net".
        # nn.Sequential runs each part in order, one after another.
        self.net = nn.Sequential(
            # Flatten stretches the 2D picture grid into one flat row of 784 numbers.
            # Example: a 28 by 28 grid becomes a single line of 784 values.
            nn.Flatten(),

            # First Linear layer: 128 detectives, each with 784 weights and a bias.
            # They do their math on the 784 numbers and output 128 numbers.
            nn.Linear(784, 128),

            # ReLU checks the 128 numbers and turns every negative number into 0,
            # keeping positive numbers as they are.
            nn.ReLU(),

            # Second Linear layer: 10 detectives, each with 128 weights and a bias.
            # They take the numbers from ReLU and output 10 final category scores.
            nn.Linear(128, 10),
        )

    # forward runs EVERY time data goes through the model after it is created.
    # "self" is still that exact same model object we built in __init__.
    def forward(self, top, bottom):
        # Early fusion step: glue the top half and bottom half of the image together first.
        # Example: two 14 row pieces stacked along dim=2 become one 28 row image.
        x = torch.cat([top, bottom], dim=2)

        # Send the glued image through self.net (Flatten, Linear, ReLU, Linear)
        # and return the 10 scores.
        return self.net(x)


# A helper function: builds ONE small model for either one of the two chunks of the sliced pictures.
# We write it once, so we can build the top model and bottom model from it.
# "out_size" is how many numbers the model gives at the end.
def make_half_model(out_size):
    # Sequential runs the layers one after another, in order.
    return nn.Sequential(
        # Flatten stretches the 14 by 28 half into one line of 392 numbers.
        nn.Flatten(),

        # 128 detectives, each with 392 weights and a bias.
        # They give 128 numbers.
        nn.Linear(392, 128),

        # Every negative number becomes 0.
        nn.ReLU(),

        # out_size detectives, each with 128 weights and a bias.
        # If out_size is 10, we get 10 class scores.
        nn.Linear(128, out_size),
    )



# LateFusion is a blueprint for a model with two separate machines.
# Each machine reads one slice. Their final scores are averaged.
class LateFusion(nn.Module):

    # __init__ runs ONCE, when a real model is built from this blueprint.
    def __init__(self):
        # Same wiring line as before, so "self" can hold layers and weights.
        super().__init__()

        # FIRST call of the helper: builds a machine for the top slice.
        # 10 means it ends with 10 class scores.
        self.top_model = make_half_model(10)

        # SECOND call of the helper: builds a brand new machine for the bottom slice.
        # Same recipe, but its own fresh random weights.
        self.bottom_model = make_half_model(10)

    # forward runs EVERY time pictures go in.
    def forward(self, top, bottom):
        # The top slice goes only into the top machine. We get 10 scores.
        # top slices goes to the top_model section of the main machine which we are referencing as self here. Then save it to top_scores. 
        top_scores = self.top_model(top)

        # The bottom slice goes only into the bottom machine. We get 10 scores.
        bottom_scores = self.bottom_model(bottom)

        # Average the two sets of scores, class by class.
        # Example: Boot scores 6 and 4 become (6 + 4) / 2 = 5.
        return (top_scores + bottom_scores) / 2


# IntermediateFusion is a blueprint for a model with three teams of detectives:
# Team A reads the top slice, Team B reads the bottom slice, and the Boss team reads their notes.
class IntermediateFusion(nn.Module):

    # __init__ runs ONCE, when a real model is built from this blueprint.
    def __init__(self):
        # Same wiring line as before, so "self" can hold layers and weights.
        super().__init__()

        # Team A: the machine for the TOP slice. The 128 means it ends with 128 notes, not 10 scores.
        # Inside this machine there are two layers of detectives:
        #   Layer 1: 128 detectives. Each one has 392 weights and a bias,
        #            because each one reads all 392 pixels of the top slice.
        #            They give 128 numbers. Then ReLU turns the negative ones into 0.
        #   Layer 2: 128 detectives. Each one has 128 weights and a bias,
        #            because each one reads the 128 numbers from layer 1.
        #            They give 128 new numbers. We call these numbers "notes".
        self.top_model = make_half_model(128)

        # Team B: the machine for the BOTTOM slice. Same recipe as Team A,
        # but these are different detectives with their own random weights.
        # They only ever read the bottom slice, and they also give 128 notes.
        self.bottom_model = make_half_model(128)

        # The Boss team (the classifier): 10 detectives, one for each clothing type.
        # Each Boss detective has 256 weights and a bias,
        # because each one reads all 256 notes (128 from Team A + 128 from Team B).
        # They give 10 scores.
        self.classifier = nn.Linear(256, 10)

    # forward runs EVERY time pictures go in.
    def forward(self, top, bottom):
        # The top slice goes to Team A only.
        # Layer 1 detectives read the pixels, layer 2 detectives read layer 1's numbers.
        # Result: 128 notes about the top slice (for each picture).
        top_notes = self.top_model(top)

        # The bottom slice goes to Team B only.
        # Result: 128 notes about the bottom slice (for each picture).
        bottom_notes = self.bottom_model(bottom)

        # Hand both teams' notes to the Boss team.
        # Each picture has one row of 128 notes from Team A and one row of 128 notes from Team B.
        # We place them side by side, so each picture's row becomes 256 notes.
        # Nothing is added or mixed. Example: [a, b] and [c, d] become [a, b, c, d].
        # dim=1 means "glue across the row".
        # (dim=0 would stack pictures on top of each other, which we do NOT want.)
        # There is no ReLU here on purpose. The Boss detectives should see the notes as they are.
        both = torch.cat([top_notes, bottom_notes], dim=1)

        # The 10 Boss detectives each read the 256 notes and give one score.
        # Result: 10 scores per picture. The biggest score is the answer.
        return self.classifier(both)