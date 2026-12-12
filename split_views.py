import torch
from torchvision import datasets, transforms

transform = transforms.ToTensor()
train_data = datasets.FashionMNIST(
    root="data", train=True, download=True, transform=transform
)

# Take the first picture
image, label = train_data[0]

# Cut it in two. The format is [channel, rows, columns].
# 0:14 means rows 0 up to (but not including) 14.
top = image[:, 0:14, :]
bottom = image[:, 14:28, :]

print("Full image shape:", image.shape)
print("Top half shape:", top.shape)
print("Bottom half shape:", bottom.shape)

# Save a picture so we can SEE the two halves
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(9, 3))
axes[0].imshow(image[0], cmap="gray")
axes[0].set_title("Full")
axes[1].imshow(top[0], cmap="gray")
axes[1].set_title("Top view")
axes[2].imshow(bottom[0], cmap="gray")
axes[2].set_title("Bottom view")
for ax in axes:
    ax.axis("off")
plt.savefig("halves.png")
print("Saved halves.png")
