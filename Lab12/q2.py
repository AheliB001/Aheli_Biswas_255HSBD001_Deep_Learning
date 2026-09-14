import torch
from torch import nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt


transform = transforms.ToTensor()
train_data = datasets.CIFAR10(
    "data",
    train=True,
    download=True,
    transform=transform
)

train_loader = DataLoader(
    train_data,
    batch_size=64,
    shuffle=True
)


def create_model(layers):
    network = [
        nn.Conv2d(3, 32, 3, padding=1),
        nn.ReLU()
    ]

    #Add extra convolution layers
    for i in range(layers - 1):
        network.append(nn.Conv2d(32, 32, 3, padding=1))
        network.append(nn.ReLU())

    # Reduce image size
    network.append(nn.MaxPool2d(2))

    network.extend([
        nn.Flatten(),
        nn.Linear(32 * 16 * 16, 10)
    ])

    return nn.Sequential(*network)


#TRAIN CNNs WITH DIFFERENT NUMBER OF LAYERS

layer_values = [1, 2, 3, 4, 5]
train_errors = []

for layers in layer_values:
    print("\nTraining", layers, "layers")
    model = create_model(layers)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.01
    )

    #Train for a small number of epochs
    for epoch in range(2):

        for X, y in train_loader:
            prediction = model(X)
            loss = loss_fn(prediction, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    #Training error = loss
    train_errors.append(loss.item())
    print("Training Error:", loss.item())

#PLOT TRAINING ERROR VS NUMBER OF LAYERS

plt.plot(
    layer_values,
    train_errors,
    marker="o"
)
plt.xlabel("Number of Layers")
plt.ylabel("Training Error")
plt.title("Training Error vs Number of Layers")
plt.grid()
plt.show()