# Bring in PyTorch, the main tool box.
import torch

# Bring in "nn", the part of PyTorch that has layers and loss functions.
# I need it below for nn.CrossEntropyLoss().
import torch.nn as nn

# DataLoader hands the pictures to my model in small groups called batches.
# Why: my model learns from 128 pictures at a time, not from one, and not from all 60,000 at once.
from torch.utils.data import DataLoader

# datasets: a shelf of ready-made picture collections (Fashion-MNIST is one).
# transforms: tools that change pictures into a form my model can use.
from torchvision import datasets, transforms


# This function cuts a batch of full pictures into a top slice and a bottom slice.
# What arrives in "images" is a pile of pictures with 4 slots: [batch, dial, rows, columns]
#   batch   = 128 -> 128 pictures in the pile
#   dial    = 1   -> each pixel has 1 number (how bright it is)
#   rows    = 28  -> each picture is 28 boxes tall
#   columns = 28  -> each picture is 28 boxes wide
# I did not type these numbers. ToTensor and DataLoader (below) already made the pile this shape.
def split_views(images):
    # The square brackets have 4 slots, one for each of the 4 numbers above.
    # A lone ":" means "keep everything in this slot, change nothing".
    # I use ":" instead of a number because I want ALL pictures, ALL of the dial, ALL columns.
    # If I typed 128 instead of ":", my code would break whenever a batch has fewer
    # than 128 pictures (the last batch of the epoch is smaller). ":" always fits.
    #
    # Only the rows slot has real numbers: 0:14 means "start at row 0, stop before row 14".
    # That keeps rows 0 to 13 = 14 rows = the top half.
    # Result shape: [128, 1, 14, 28]
    top = images[:, :, 0:14, :]

    # Same idea, but the rows slot is 14:28 = rows 14 to 27 = 14 rows = the bottom half.
    # Row 14 is the first row of the bottom, so no row is lost and none is used twice.
    # Result shape: [128, 1, 14, 28]
    bottom = images[:, :, 14:28, :]

    # Hand both slices back to me.
    return top, bottom


# This function builds two loaders: one for training, one for testing.
# batch_size=128 is a default. It means "128 pictures per batch" unless I say otherwise.
def get_loaders(batch_size=128):
    # A transform is a small step that changes each picture as it is loaded.
    # ToTensor does two things:
    #   1. Turns the picture file into a tensor (a box of numbers PyTorch can use).
    #   2. Squeezes every pixel from 0-255 into 0.0-1.0.
    #      Example: pixel 255 (white) becomes 1.0, pixel 0 (black) becomes 0.0, 128 becomes about 0.5.
    #      Why: small numbers like 0 to 1 make my training smooth and stable.
    #      Big numbers like 255 make my weights jump around wildly.
    # ToTensor also puts the dial first, so each picture becomes [1, 28, 28].
    transform = transforms.ToTensor()

    # Make my TRAINING set: the 60,000 pictures my model learns from.
    train_data = datasets.FashionMNIST(
        # root="data": the name of the folder on my computer where the pictures are stored.
        # I already have a folder called "data" in my project. Python looks there first.
        root="data",

        # train=True: give me the 60,000 TRAINING pictures.
        # (It does not start any training. It only picks which pile of pictures I want.)
        train=True,

        # download=True: if the pictures are not in my "data" folder yet, fetch them from the internet.
        # If they are already there (like now), nothing is downloaded again.
        download=True,

        # transform=transform: apply the ToTensor step above to every picture as it is loaded.
        # This is how the 0-255 values become 0.0-1.0.
        transform=transform,
    )

    # Make my TESTING set: 10,000 different pictures my model never learns from.
    # Why separate? To check if my model learned real patterns, not just memorized the training pictures.
    # Same settings, but train=False picks the 10,000 TESTING pictures.
    test_data = datasets.FashionMNIST(
        root="data", train=False, download=True, transform=transform
    )

    # Wrap my training pictures in a DataLoader. It hands them over 128 at a time.
    # It also stacks the 128 pictures into one pile, which adds the batch slot: [128, 1, 28, 28].
    # shuffle=True mixes the order every epoch, so my model can't memorize "picture 5 always comes after picture 4".
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)

    # Same for testing, but no shuffle. The order doesn't matter when I only measure accuracy.
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    # Hand both loaders back to me.
    return train_loader, test_loader


# This function runs ONE full round of practice on all 60,000 training pictures.
# One full round is called an EPOCH.
#
# model     = the model I am training (EarlyFusion, LateFusion, or IntermediateFusion).
# loader    = the tool that gives me 128 pictures and their 128 correct labels at a time.
# optimizer = the tool that updates my model's weights using the gradients I calculate.
def train_one_epoch(model, loader, optimizer, modality_dropout=0.0):
    #
    # NEW IN PROJECT 2: the argument "modality_dropout".
    #
    # Project 1 trained with both slices visible in every picture, always.
    # This new argument lets me hide one slice while training.
    #
    # modality_dropout = the chance that a training picture loses one slice.
    #   0.0  means never. This is exactly Project 1.
    #   0.3  means about 3 pictures out of every 10 lose one slice. This is Project 2.
    #
    # Why would I ever hide a slice from my own model while teaching it?
    # Example: a student who only ever practises with the full textbook open
    # freezes in an exam when one page is missing.
    # A student who sometimes practises with a page covered learns to cope.
    # Hiding a slice during training is the same idea for my model.
    # It teaches my model to lean on NEITHER slice too much.
    # This trick is called "modality dropout". "Modality" = one view. "Dropout" = hide it.
    #
    # IMPORTANT: I wrote the default as 0.0 on purpose.
    # A default of 0.0 means "if nobody asks me to hide a slice, hide nothing".
    # So run_experiment.py can keep calling train_one_epoch(model, loader, optimizer)
    # with only three arguments, and Project 1 behaves exactly as before.
    # That way Project 1 and Project 2 share ONE training function, not two copies.

    # I tell my model that it is in training mode.
    model.train()

    # I create the mistake checker for my 10 clothing categories.
    # My model gives each picture 10 scores, one for each category.
    # The correct label tells PyTorch which category is actually right.
    # CrossEntropyLoss compares the scores with the correct labels
    # and produces one average mistake number for the batch.
    loss_fn = nn.CrossEntropyLoss()

    # I repeat the following steps until my model has practised on every batch.
    # Each batch contains up to 128 pictures and their correct labels.
    for images, labels in loader:

        # First, I split every picture into two views.
        # The top view contains rows 0 to 13.
        # The bottom view contains rows 14 to 27.
        # Both views are passed into my fusion model.
        top, bottom = split_views(images)

        # ---------- PROJECT 2 STEP: HIDE ONE SLICE BY CHANCE ----------
        #
        # I only do this when modality_dropout is bigger than 0.
        # When it is 0.0, I skip this whole block, so Project 1 is untouched.
        if modality_dropout > 0.0:

            # How many pictures are in this batch?
            # Most batches have 128 pictures, but the last batch of an epoch may have fewer.
            # Example: 60,000 pictures / 128 = 468 full batches, plus one batch of 96.
            # I read the real number from the labels instead of typing 128,
            # so the smaller last batch does not break the random numbers.
            #
            # (In Project 1, evaluate() already used this same "n" idea.)
            n = labels.shape[0]

            # COIN FLIP 1: Which pictures lose a slice this time?
            # torch.rand(n) gives me n random numbers between 0.0 and 1.0, one per picture.
            # I compare each number with modality_dropout.
            # If the random number is smaller than 0.3, that picture loses a slice.
            # Example with modality_dropout = 0.3:
            #   Random numbers: [0.11, 0.87, 0.29, 0.55]
            #   Compare < 0.3:  [True, False, True, False]
            #   So picture 1 and picture 3 lose a slice. Pictures 2 and 4 keep both.
            #
            # Why no separate "generator" here, when evaluate() has one?
            # In evaluate() I want the SAME broken pictures for all three models,
            # so I seed a generator myself. Here I want the OPPOSITE:
            # new random pictures on every batch and every epoch.
            # The global random seed (torch.manual_seed, set in run_experiment_dropout.py)
            # still makes the whole run repeatable, so nothing is lost.
            lose_one = torch.rand(n) < modality_dropout

            # COIN FLIP 2: For those pictures, which slice should go, top or bottom?
            # Another n random numbers. Below 0.5 means "take the top".
            # 0.5 or above means "take the bottom".
            # So the top disappears about half the time and the bottom about half the time,
            # which keeps the two views symmetric and the experiment fair.
            # Example:
            #   Random numbers: [0.31, 0.88, 0.05, 0.62]
            #   Compare < 0.5:  [True, False, True, False]
            #   True  = this picture would lose its TOP slice
            #   False = this picture would lose its BOTTOM slice
            pick_top = torch.rand(n) < 0.5

            # I combine the two coin flips, exactly as evaluate() does.
            # "&" means BOTH must be true.
            # A picture loses its top slice only if:
            #   1. it was chosen to lose a slice (lose_one), AND
            #   2. the top was picked (pick_top).
            blank_top = lose_one & pick_top

            # "~" means NOT, so ~pick_top is true where the bottom was picked.
            # A picture loses its bottom slice only if:
            #   1. it was chosen to lose a slice, AND
            #   2. the bottom was picked (~pick_top).
            blank_bottom = lose_one & ~pick_top

            # At last I really erase the chosen slices.
            # top[blank_top] = 0 does two things at once:
            #   it picks only the pictures where blank_top is True,
            #   and it sets every pixel of those top slices to 0.
            # Zero means pure black = no information at all, the same meaning
            # "missing view" has when I test.
            # Pictures where blank_top is False are not touched.
            top[blank_top] = 0
            bottom[blank_bottom] = 0

        # Picture 1 with modality_dropout = 0.3, worked through as an example:
        #   lose_one[1] was True and pick_top[1] was True,
        #   so top[1] is now all zeros and bottom[1] is unchanged.
        # My model still receives 128 top slices and 128 bottom slices.
        # But about 38 of the 128 pictures lost a slice (30% of 128),
        # and that 38 is split roughly in half: about 19 tops and about 19 bottoms.
        # My model cannot tell a real black sleeve from a missing view,
        # so it learns to predict from whatever remains. That is the whole trick.

        # STEP 1: MAKE A GUESS
        # I give the top and bottom views to my model.
        # For each picture, my model returns 10 scores.
        # The position of each score represents a clothing category:
        # first score = category 0, second = category 1, and so on.
        scores = model(top, bottom)

        # STEP 2: MEASURE THE MISTAKE
        # I give the scores and the correct labels to my mistake checker.
        #
        # The label is a position number, not a score.
        # For example, label 3 means the correct answer is category 3.
        # So PyTorch checks the FOURTH score in that picture's row.
        #
        # Here is a small example with only 3 categories.
        # My real model has 10 categories, but the same idea applies.
        #
        # My model's scores:
        #   category 0 = 2.0
        #   category 1 = 1.0
        #   category 2 = 0.1
        #
        # Suppose the correct label is 0.
        # That means category 0 is the correct answer.
        #
        # CrossEntropyLoss internally performs these calculations:
        #
        # 1. It turns the scores into positive numbers using e^score.
        #    e^2.0 = 7.39
        #    e^1.0 = 2.72
        #    e^0.1 = 1.11
        #    Total = 11.22
        #
        # 2. It divides each number by the total to get its share.
        #    category 0 = 7.39 / 11.22 = 0.66
        #    category 1 = 2.72 / 11.22 = 0.24
        #    category 2 = 1.11 / 11.22 = 0.10
        #
        # 3. It looks at the share belonging to the correct category.
        #    The correct category is 0, so its share is 0.66.
        #    Mistake = -ln(0.66) = about 0.42
        #
        # If the correct category had a share of 0.10:
        #    Mistake = -ln(0.10) = about 2.30
        #    This is a much bigger mistake because my model gave
        #    the correct answer a much smaller share.
        #
        # If the correct category had a share of 0.98:
        #    Mistake = -ln(0.98) = about 0.02
        #    This is a very small mistake because my model was
        #    giving the correct answer almost all the share.
        #
        # PyTorch calculates this for all pictures in the batch
        # and averages their mistakes into one loss number.
        loss = loss_fn(scores, labels)

        # STEP 3: CALCULATE THE GRADIENTS (BACKPROPAGATION)
        #
        # Before calculating new gradients, I clear the old ones.
        # PyTorch adds new gradients to the gradients already stored.
        #
        # Example:
        #   Old gradient = 8.0
        #   New gradient = 5.0
        #   Without clearing: 8.0 + 5.0 = 13.0
        #   After clearing:  0.0 + 5.0 = 5.0
        #
        # I only want the gradients from the current batch.
        optimizer.zero_grad()

        # My real model has around 100,000 weights.
        # Each weight needs its own gradient.
        # Changing every weight separately and checking the loss
        # would take far too long.
        #
        # Instead, I use the CHAIN RULE.
        # I start with the loss and follow the calculations backwards.
        #
        # To understand the backward process, I use a tiny example
        # with one pixel and THREE detectives.
        # Each detective multiplies the number received by their own weight.
        #
        # MY THREE DETECTIVES:
        #   Pixel x = 2.0
        #   Detective 0 weight = 4.0
        #   Detective 1 weight = 3.0
        #   Detective 2 weight = 0.5
        #
        # FIRST, I follow the numbers FORWARD:
        #
        #   Detective 0 receives pixel 2.0.
        #   My first note = 2.0 * 4.0 = 8.0
        #
        #   Detective 1 receives note 8.0.
        #   My second note = 8.0 * 3.0 = 24.0
        #
        #   Detective 2 receives note 24.0.
        #   My final score = 24.0 * 0.5 = 12.0
        #
        # Suppose my correct target score is 13.0.
        # My mistake is:
        #   (prediction - target)^2
        #   (12.0 - 13.0)^2 = 1.0
        #
        # NOW, I follow the calculations BACKWARDS.
        #
        # FIRST: I find the starting backward signal.
        # My loss is (score - 13.0)^2.
        # Its derivative with respect to the score is:
        #   2 * (12.0 - 13.0) = -2.0
        # (A derivative means: how fast the loss changes when the score changes.)
        #
        # So my starting backward signal is -2.0.
        # The signal will get modified on each step and change the number.
        # But it will stay there until the end.
        # Each detective will have to deal with two multiplications.
        # One is the note number given to them by the previous detective
        # which will multiply with the signal number.
        # It will be called a gradient.
        #
        # And the other is the signal number multiplied by its own weights.
        # Which will be carried as the new signal to the previous weight
        # which will repeat the same two steps.
        # Except for the very first weight.
        # Very first weight does not receive any notes from previous weight.
        # So we will only calculate the signal number with the input it uses.
        #
        # DETECTIVE 2:
        # I first calculate the gradient for Detective 2's weight.
        #
        # Going forward, Detective 2 multiplied:
        #   its input note 24.0 * its weight 0.5 = score 12.0
        #
        # The input note was 24.0.
        # So I multiply my current backward signal by that input:
        #   -2.0 * 24.0 = -48.0
        #
        # My gradient for Detective 2's weight is -48.0.
        #
        # Now I pass the backward signal to Detective 1.
        # Going forward, Detective 2 multiplied its input by its own weight 0.5.
        # So I multiply the current signal by Detective 2's weight:
        #   -2.0 * 0.5 = -1.0
        #
        # My new backward signal is -1.0.
        #
        # DETECTIVE 1:
        # I now calculate the gradient for Detective 1's weight.
        #
        # Going forward, Detective 1 received note 8.0.
        # So I multiply my current backward signal by that input:
        #   -1.0 * 8.0 = -8.0
        #
        # My gradient for Detective 1's weight is -8.0.
        #
        # Now I pass the backward signal to Detective 0.
        # Going forward, Detective 1 multiplied its input by its own weight 3.0.
        # So I multiply the current signal by Detective 1's weight:
        #   -1.0 * 3.0 = -3.0
        #
        # My new backward signal is -3.0.
        #
        # DETECTIVE 0:
        # I calculate the gradient for Detective 0's weight.
        #
        # Going forward, Detective 0 received the original pixel 2.0.
        # So I multiply my current backward signal by that input:
        #   -3.0 * 2.0 = -6.0
        #
        # My gradient for Detective 0's weight is -6.0.
        #
        # My three weight gradients are:
        #   Detective 0 = -6.0
        #   Detective 1 = -8.0
        #   Detective 2 = -48.0
        #
        # This is a tiny example to explain the chain rule.
        # My real model has Linear layers, ReLU, and many weights and biases.
        # PyTorch follows the same backward principle through those operations.
        # It calculates the gradients for all the trainable weights and biases.
        #
        #  (One added benefit of my actual model is having ReLU. Where ReLU turns a number into 0,
        #  the backward signal is blocked there. Where the number was positive,
        #  the signal passes through unchanged.)
        #
        # IMPORTANT: backward() calculates and stores the gradients.
        # It does NOT update my weights yet.
        loss.backward()

        # STEP 4: UPDATE MY WEIGHTS
        # Now that every trainable weight has its gradient,
        # my optimizer can use those gradients to update the weights.
        #
        # The basic update rule is:
        #   new weight = old weight - (learning rate * gradient)
        #
        # I subtract the gradient because I want to move in the direction
        # that lowers my loss, not the direction that increases it.
        #
        # EXAMPLE A: POSITIVE GRADIENT
        #   Old weight = 3.0
        #   Gradient = +8.0
        #   Learning rate = 0.001
        #
        #   New weight = 3.0 - (0.001 * 8.0)
        #              = 3.0 - 0.008
        #              = 2.992
        #
        # The positive gradient tells me that increasing this weight
        # would increase my loss, so the update moves it down.
        #
        # EXAMPLE B: NEGATIVE GRADIENT
        #   Old weight = 3.0
        #   Gradient = -2.0
        #   Learning rate = 0.001
        #
        #   New weight = 3.0 - (0.001 * -2.0)
        #              = 3.0 - (-0.002)
        #              = 3.002
        #
        # The negative gradient tells me that increasing this weight
        # would decrease my loss, so the update moves it up.
        #
        # These are small changes because the learning rate is small.
        # The optimizer performs the updates for all trainable weights
        # using the gradients calculated by loss.backward().
        #
        # (I will use Adam, which adjusts the step size per weight.
        #  The direction idea is the same: move opposite to the gradient.)
        optimizer.step()

        # My model has now completed one training step for this batch:
        #   1. It made predictions.
        #   2. It measured its mistakes.
        #   3. It calculated gradients by working backwards.
        #   4. It updated its weights.
        #
        # The next batch starts the same process again.
        # zero_grad() clears the previous batch's gradients before
        # the next backward pass.


# This function measures my model's accuracy on the 10,000 test pictures,
# while blanking out one slice in some of the pictures.
#
# model        = the model I am testing.
# loader       = the test_loader, which gives me 128 test pictures and their labels at a time.
# missing_rate = the chance that a picture loses one slice. 0.0 = never, 0.5 = half, 1.0 = always.
#                Example: 0.25 means about 1 in 4 pictures has one blank slice.
# seed         = a starting number for my random coin flips.
#                The same seed gives the same flips, so every model faces the same broken pictures.
# For example, lets say at seed=0, picture 0, 2, 5, 8 are going to lose a slice of them
# If I have seed=0 for all 3 models, all of them will have missing slices for those exact images.
# But if we change seed to any other number, the pattern of missing slices from images will be different. 
def evaluate(model, loader, missing_rate=0.0, seed=0):

    # I switch my model to testing mode.
    # It is no longer learning or updating its weights.
    model.eval()

    # I need two counters:
    # correct = how many pictures my model classified correctly.
    # total   = how many pictures I have checked so far.
    # Both start at zero.
    correct = 0
    total = 0

    # I create my own random number generator.
    # It makes random choices, like deciding which pictures lose a slice.
    #
    # The seed (for example, 0) gives the generator a starting number.
    # From that starting number, it produces a sequence of random numbers.
    #
    # For example, seed 0 might produce:
    # 0.23, 0.81, 0.45, 0.12...
    #
    # Every time I start the generator again with seed 0,
    # I get the same sequence:
    # 0.23, 0.81, 0.45, 0.12...
    #
    # The numbers are still random, but the sequence stays the same.
    # This means the same pictures lose the same slices every time for different models.
    generator = torch.Generator().manual_seed(seed)

    # During training, I needed gradients to update my weights.
    # But now I am only checking how well my model performs.
    # I do not need gradients or weight updates.
    # no_grad() tells PyTorch to skip gradient calculations here.
    # This makes testing faster and uses less memory.
    with torch.no_grad():

        # I go through every test batch until all test pictures are checked.
        for images, labels in loader:

            # I split each picture into two views:
            # top = the top half of the picture.
            # bottom = the bottom half of the picture.
            top, bottom = split_views(images)

            # How many pictures are in this batch?
            # Most batches have 128, but the last batch may have fewer.
            n = labels.shape[0]

            # I create a random number generator with seed 0 and store it in a variable.
            # Both coin flips use this same generator.
            # The first coin flip takes the first set of random numbers.
            # The second coin flip continues from where the first one left off.
            #
            # If I create a new generator with seed 0 for each coin flip,
            # both will start from the beginning and produce the same sequence.
            # I use one shared generator to avoid that and keep both coin flips
            # moving forward through the same sequence of random numbers.

            # COIN FLIP 1: Decide which pictures lose a slice.
            # torch.rand(n) creates one random number for each picture.
            # If a number is below missing_rate, that picture loses a slice.
            #
            # Example with missing_rate = 0.5:
            #   Random numbers: [0.31, 0.88, 0.05, 0.62]
            #   Compare with 0.5: [True, False, True, False]
            #
            # Picture 1 and picture 3 lose a slice.
            # Picture 2 and picture 4 keep both slices.

            # n is based on how many images we have in this loader.
            # n=4 means we need 4 random numbers for 4 images.
            # so we can compare each random number with its image to figure out true/false.
            lose_one = torch.rand(n, generator=generator) < missing_rate

            # COIN FLIP 2: Decide whether to remove the top or bottom slice.
            # I generate another random number for each picture.
            # Below 0.5 means remove the top slice.
            # 0.5 or above means remove the bottom slice.
            #
            # Example:
            #   Random numbers: [0.31, 0.88, 0.05, 0.62]
            #   Compare with 0.5: [True, False, True, False]
            #
            # True means choose the top slice.
            # False means choose the bottom slice.
            pick_top = torch.rand(n, generator=generator) < 0.5

            # NOW I COMBINE BOTH DECISIONS.
            #
            # I already have two lists of decisions:
            #
            # 1. lose_one tells me WHICH pictures are selected to lose a slice.
            #    True  = This picture must lose one slice.
            #    False = This picture must keep both slices.
            #
            # 2. pick_top tells me WHICH HALF should be removed from each picture.
            #    True  = Choose the top slice for removal.
            #    False = Choose the bottom slice for removal.
            #
            # IMPORTANT:
            # The second coin flip happens for ALL pictures,
            # even for pictures that were not selected to lose a slice.
            #
            # For example:
            #
            #   lose_one = [True, False, True, False]
            #   pick_top = [True, True, False, False]
            #
            # Picture 1:
            #   lose_one = True  -> This picture must lose a slice.
            #   pick_top = True  -> Choose its top slice for removal.
            #
            # Picture 2:
            #   lose_one = False -> This picture must keep both slices.
            #   pick_top = True  -> Top was chosen, but this picture
            #                       was never selected to lose anything.
            #                       So nothing will be removed.
            #
            # Picture 3:
            #   lose_one = True  -> This picture must lose a slice.
            #   pick_top = False -> Choose its bottom slice for removal.
            #
            # Picture 4:
            #   lose_one = False -> This picture must keep both slices.
            #   pick_top = False -> Bottom was chosen, but this picture
            #                       was never selected to lose anything.
            #                       So nothing will be removed.
            #
            # I now need to combine these two decisions.
            # The & symbol means BOTH conditions must be True.
            #
            # FIRST: Find the pictures that must lose their TOP slice.
            #
            # For a picture to lose its top slice:
            #   1. lose_one must be True (the picture must lose a slice).
            #   2. pick_top must be True (the top must be chosen).
            #
            # Both conditions must be True.
            #
            # Using our example:
            #
            #   lose_one = [True, False, True, False]
            #   pick_top = [True, True, False, False]
            #
            #   Result   = [True, False, False, False]
            #
            # Only Picture 1 meets BOTH conditions.
            # So Picture 1 is selected to lose its top slice.
            blank_top = lose_one & pick_top

            # SECOND: Find the pictures that must lose their BOTTOM slice.
            #
            # I already know which pictures had the top chosen.
            # I do not need another coin flip to choose the bottom.
            #
            # I can simply reverse the existing pick_top decisions.
            #
            # The ~ symbol means NOT. It reverses every True and False:
            #
            #   pick_top  = [True, True, False, False]
            #   ~pick_top = [False, False, True, True]
            #
            # Now ~pick_top identifies the pictures where the BOTTOM
            # was chosen instead of the top.
            #
            # For a picture to lose its bottom slice:
            #   1. lose_one must be True (the picture must lose a slice).
            #   2. ~pick_top must be True (the bottom must be chosen).
            #
            # Again, BOTH conditions must be True.
            #
            # Using our example:
            #
            #   lose_one  = [True, False, True, False]
            #   ~pick_top = [False, False, True, True]
            #
            #   Result    = [False, False, True, False]
            #
            # Only Picture 3 meets BOTH conditions.
            # So Picture 3 is selected to lose its bottom slice.
            blank_bottom = lose_one & ~pick_top

            # FINALLY: ACTUALLY REMOVE THE SELECTED SLICES.
            #
            # So far, I have only identified WHICH pictures lose
            # their top slice and WHICH pictures lose their bottom slice.
            # I have not actually changed any picture yet.
            #
            # blank_top contains True for pictures that must lose their top.
            # blank_bottom contains True for pictures that must lose their bottom.
            #
            # Using our example:
            #
            #   blank_top    = [True, False, False, False]
            #   blank_bottom = [False, False, True, False]
            #
            # The first line selects Picture 1's top slice
            # and replaces all its pixel values with zero.
            #
            # The second line selects Picture 3's bottom slice
            # and replaces all its pixel values with zero.
            #
            # Pictures 2 and 4 are untouched because both their
            # blank_top and blank_bottom decisions are False.
            #
            # Zero represents a completely black slice with no image information.
            top[blank_top] = 0
            bottom[blank_bottom] = 0

            # I pass both views into my model to get its predictions.
            # Each picture gets 10 scores, one for each clothing category.
            # With 128 pictures, the shape is [128, 10].
            scores = model(top, bottom)

            # My model gives 10 scores for each picture.
            # I need to turn those scores into one final category prediction.
            #
            # argmax(dim=1) looks across the 10 scores of each picture
            # and finds the POSITION of the biggest score.
            # That position is my model's predicted category.
            #
            # Example:
            #   Scores = [0.2, -1.0, 0.5, 4.7, ...]
            #   The biggest score is 4.7.
            #   It is at position 3, so my model predicts category 3.
            #
            # It does this separately for all 128 pictures.
            # Result: one predicted category for each picture.
            # Shape: [128].
            predictions = scores.argmax(dim=1)

            # Now I compare my model's predictions with the correct labels.
            #
            # Example:
            #   My predictions = [3, 0, 9, 2]
            #   Correct labels = [3, 0, 7, 2]
            #
            # Comparing them gives:
            #   [True, True, False, True]
            #
            # True means my prediction matches the correct answer.
            # False means my prediction is wrong.
            #
            # .sum() counts how many True values there are.
            # Here, 3 pictures were classified correctly.
            # .item() turns that count into a normal Python number.
            #
            # I add this batch's correct answers to my running counter.
            # correct += 3 means I add these 3 correct answers to my existing counter.
            # If correct was already 10, it becomes 10 + 3 = 13.
            correct += (predictions == labels).sum().item()

            # I also count how many pictures were in this batch.
            # n is the actual number of pictures, so the smaller last batch is counted correctly.
            total += n

    # After checking every test picture, I calculate my final accuracy.
    #
    # Accuracy = number of correct predictions / total pictures.
    #
    # Example:
    #   correct = 8,700
    #   total = 10,000
    #   Accuracy = 8,700 / 10,000 = 0.87 = 87%
    #
    # I return the final accuracy.
    return correct / total
