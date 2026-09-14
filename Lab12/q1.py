# Import PyTorch
import torch
from torch import nn
from torchvision import datasets
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader

train_data = datasets.MNIST(
    "data",
    train=True,
    download=True,
    transform=ToTensor()
)

test_data = datasets.MNIST(
    "data",
    train=False,
    download=True,
    transform=ToTensor()
)

#data in batches

train_loader = DataLoader(
    train_data,
    batch_size=64,
    shuffle=True
)

test_loader = DataLoader(
    test_data,
    batch_size=64
)

#CNN

model = nn.Sequential(

    #Input: 1 channel, 28 x 28 image
    #1 input channel → 16 feature maps
    nn.Conv2d(1, 16, kernel_size=3, padding=1),
    nn.ReLU(),

    #Reduce image size by half
    nn.MaxPool2d(2),

    #16 feature maps → 32 feature maps
    nn.Conv2d(16, 32, kernel_size=3, padding=1),
    nn.ReLU(),

    #Reduce size again
    nn.MaxPool2d(2),

    #Convert feature maps into a vector
    nn.Flatten(),

    #32 × 7 × 7 = 1568 inputs
    nn.Linear(32 * 7 * 7, 128),
    nn.ReLU(),

    #Output: 10 digits (0–9)
    nn.Linear(128, 10)
)

print(model)

#Loss fn and optimizer
#CrossEntropyLoss is used for classification
loss_fn = nn.CrossEntropyLoss()

#Adam updates the weights
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

#Train CNN

epochs = 5
for epoch in range(epochs):
    model.train()
    for X, y in train_loader:
        prediction = model(X)
        loss = loss_fn(prediction, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(
        "Epoch:", epoch + 1,
        "Loss:", loss.item()
    )

#Test CNN
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for X, y in test_loader:
        prediction = model(X)
        predicted = prediction.argmax(1)
        correct += (predicted == y).sum().item()
        total += len(y)

accuracy = correct / total
print("Test Accuracy:", accuracy)