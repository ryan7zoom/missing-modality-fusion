import torch
from torchvision import datasets, transforms

# ToTensor turns a picture into numbers between 0 and 1
transform = transforms.ToTensor()

# Download the training data into a folder called "data"
train_data = datasets.FashionMNIST(
    root="data", train=True, download=True, transform=transform
)

# Look at the first picture
image, label = train_data[0]

print("Number of training pictures:", len(train_data))
print("Image shape:", image.shape)
print("Label of first picture:", label)
print("Smallest pixel value:", image.min().item())
print("Biggest pixel value:", image.max().item())
