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

test_data = datasets.FashionMNIST(
    "data",
    train=False,
    download=True,
    transform=ToTensor()
)

#Load data in batches

train_loader = DataLoader(
    train_data,
    batch_size=64,
    shuffle=True
)

test_loader = DataLoader(
    test_data,
    batch_size=64
)

#Batch normalization from scratch

def batch_normalization(x):

    #Calculate mean of each feature across the batch
    mean = x.mean(dim=0, keepdim=True)

    #Calculate variance of each feature
    variance = x.var(dim=0, keepdim=True, unbiased=False)

    #Normalize the values
    x = (x - mean) / torch.sqrt(variance + 1e-5)

    return x

#Layer normalization

def layer_normalization(x):

    #Calculate mean for each sample
    mean = x.mean(dim=1, keepdim=True)

    #Calculate variance for each sample
    variance = x.var(dim=1, keepdim=True, unbiased=False)

    #Normalize the values
    x = (x - mean) / torch.sqrt(variance + 1e-5)

    return x

#Deep NN

model = nn.Sequential(
    nn.Flatten(),

    nn.Linear(28 * 28, 128),
    nn.ReLU(),

    nn.Linear(128, 64),
    nn.ReLU(),

    nn.Linear(64, 10)
)

print(model)

#loss fn and optimizer

loss_fn = nn.CrossEntropyLoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.001
)

#Train

for epoch in range(5):

    model.train()

    for X, y in train_loader:
        X = X.view(X.size(0), -1)
        X = batch_normalization(X)
        X = layer_normalization(X)
        prediction = model[1:](X)
        loss = loss_fn(prediction, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(
        "Epoch:",
        epoch + 1,
        "Loss:",
        loss.item()
    )

#test model

model.eval()
correct = 0
total = 0

with torch.no_grad():

    for X, y in test_loader:
        X = X.view(X.size(0), -1)
        X = batch_normalization(X)
        X = layer_normalization(X)
        prediction = model[1:](X)
        predicted = prediction.argmax(1)
        correct += (predicted == y).sum().item()
        total += len(y)

print("Accuracy:", correct / total)