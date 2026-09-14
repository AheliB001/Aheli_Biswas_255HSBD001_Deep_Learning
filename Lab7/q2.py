import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets
from torchvision.transforms import ToTensor

dataset = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=ToTensor()
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=ToTensor()
)

#90% for training and 10% for validation
train_size = int(0.9 * len(dataset))
val_size = len(dataset) - train_size

train_data, val_data = random_split(
    dataset,
    [train_size, val_size]
)

#Hyperparameters

#Batch size = number of images processed at one time
batch_size = 64

learning_rate = 0.001
epochs = 20

#Dataloaders

train_loader = DataLoader(
    train_data,
    batch_size=batch_size,
    shuffle=True
)

val_loader = DataLoader(
    val_data,
    batch_size=batch_size
)

test_loader = DataLoader(
    test_data,
    batch_size=batch_size
)

#Deep NN

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 256),        #1st hidden layer
    nn.ReLU(),

    nn.Linear(256, 128),     #2nd hidden layer
    nn.ReLU(),

    nn.Linear(128, 64),     #3rd hidden layer
    nn.ReLU(),

    nn.Linear(64, 10)       #Output layer: 10 FashionMNIST classes
)

print(model)

#Loss fn and optimizer

#used for multi-class classification
loss_fn = nn.CrossEntropyLoss()

#SGD updates the weights
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=learning_rate
)

#Training with early stopping

#Best validation loss seen so far
best_val_loss = float("inf")

#Number of epochs to wait if validation loss does not improve
patience=3

#Counts epochs without improvement
counter = 0

for epoch in range(epochs):
    model.train()       #TRAINING
    train_loss = 0

    for X, y in train_loader:
        prediction = model(X)       #Forward pass
        loss = loss_fn(prediction, y)       #Calculate loss
        optimizer.zero_grad()       #Clear previous gradients
        loss.backward()     # Backprop
        optimizer.step()        #Update weights
        train_loss += loss.item()


    model.eval()        #VALIDATION
    val_loss = 0

    with torch.no_grad():
        for X, y in val_loader:
            prediction = model(X)
            loss = loss_fn(prediction, y)
            val_loss += loss.item()

    #Average losses
    train_loss = train_loss / len(train_loader)
    val_loss = val_loss / len(val_loader)

    print(
        "Epoch:", epoch + 1,
        "Train Loss:", round(train_loss, 4),
        "Validation Loss:", round(val_loss, 4)
    )

    #Early stopping

    if val_loss < best_val_loss:        #Check whether validation loss improved
        best_val_loss = val_loss        #Save the best validation loss
        counter = 0     #Reset counter

    else:
        counter += 1        #Validation loss did not improve
        if counter >= patience:     #Stop training if it has not improved for 3 epochs
            print("Early stopping!")
            break


model.eval()

correct = 0
total = 0

with torch.no_grad():
    for X, y in test_loader:
        prediction = model(X)
        #Select class with highest score
        predicted_class = prediction.argmax(1)
        correct += (predicted_class == y).sum().item()
        total += y.size(0)

accuracy = correct / total
print("Test Accuracy:", accuracy)