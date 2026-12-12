import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

transform = transforms.ToTensor()

train_data = datasets.FashionMNIST(
    root="data", train=True, download=True, transform=transform
)
test_data = datasets.FashionMNIST(
    root="data", train=False, download=True, transform=transform
)

# shuffle=True mixes the training pictures each epoch
train_loader = DataLoader(train_data, batch_size=128, shuffle=True)
test_loader = DataLoader(test_data, batch_size=128, shuffle=False)

# Take one batch and look at it
images, labels = next(iter(train_loader))

# Cut the batch into two views
top = images[:, :, 0:14, :]
bottom = images[:, :, 14:28, :]

print("Batch of images:", images.shape)
print("Batch of labels:", labels.shape)
print("Top views:", top.shape)
print("Bottom views:", bottom.shape)
print("Batches in train_loader:", len(train_loader))
print("Batches in test_loader:", len(test_loader))