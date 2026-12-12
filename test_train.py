# Bring in the two functions I wrote in train.py.
from train import split_views, get_loaders

# Build my two loaders (training and testing).
train_loader, test_loader = get_loaders()

# Take ONE batch of pictures and their labels from the training loader.
# next(iter(...)) means "give me just the first batch".
images, labels = next(iter(train_loader))

# Cut that batch into a top slice and a bottom slice.
top, bottom = split_views(images)

# Print the shapes, to check that everything is connected.
# Full should be [128, 1, 28, 28]: 128 pictures, 1 dial, 28 rows, 28 columns.
print("Full:", images.shape)

# Top should be [128, 1, 14, 28]: same, but only 14 rows.
print("Top:", top.shape)

# Bottom should be [128, 1, 14, 28]: the other 14 rows.
print("Bottom:", bottom.shape)