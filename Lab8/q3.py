import torch
from torch import nn
from torchvision import datasets
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader

train_data = datasets.FashionMNIST(
    "data",
    train=True,
    download=True,
    transform=ToTensor()
)

train_loader = DataLoader(
    train_data,
    batch_size=64,
    shuffle=True
)


class Model(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)


def train(optimizer):
    model = Model()     #Create a new model for each optimizer
    optimizer = optimizer(model.parameters())       #Create optimizer
    loss_fn = nn.CrossEntropyLoss()     #Loss function

    #Train for 3 epochs
    for epoch in range(3):
        for X, y in train_loader:
            prediction = model(X)
            loss = loss_fn(prediction, y)
            optimizer.zero_grad()       #Clear previous gradients
            loss.backward()
            optimizer.step()
        print("Epoch:", epoch + 1, "Loss:", loss.item())

#SGD
print("\nSGD")
train(lambda p: torch.optim.SGD(p, lr=0.01))

#SGD with Momentum
print("\nMomentum")
train(lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9))


#AdaGrad
print("\nAdaGrad")
train(lambda p: torch.optim.Adagrad(p, lr=0.01))


#Adam
print("\nAdam")
train(lambda p: torch.optim.Adam(p, lr=0.001))