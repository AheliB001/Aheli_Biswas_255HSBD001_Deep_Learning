import torch
from torch import nn
from torch.utils.data import DataLoader     #used to load data in batches
from torchvision import datasets
from torchvision.transforms import ToTensor     #converts images into PyTorch tensors

training_data = datasets.FashionMNIST(
    root="data",              #folder to store dataset
    train=True,
    download=True,            #download if not already available
    transform=ToTensor()      #convert images to tensors
)


test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=ToTensor()
)


#Create dataloaders---------

#Number of images processed at one time
batch_size = 64

#DataLoader loads training images in batches
train_loader = DataLoader(
    training_data,
    batch_size=batch_size,
    shuffle=True    #changes the order of images each time
)

#DataLoader for test data
test_loader = DataLoader(
    test_data,
    batch_size=batch_size
)


#Build the Deep NN------------


# nn.Sequential() passes the input through each layer in order

model = nn.Sequential(

    #Convert 28 × 28 image into 784 values
    nn.Flatten(),

    #Input layer: 784 inputs -> 128 neurons
    nn.Linear(28 * 28, 128),

    #Activation function
    nn.ReLU(),

    #Hidden layer: 128 -> 64 neurons
    nn.Linear(128, 64),

    #Activation function
    nn.ReLU(),

    #Output layer: 64 -> 10 classes
    nn.Linear(64, 10)
)

print(model)

#Loss Function---------

# CrossEntropyLoss is used for multi-class classification
loss_fn = nn.CrossEntropyLoss()

#Optimizer--------

#SGD updates the weights of the neural network

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.001
)

#Model training

epochs = 5

for epoch in range(epochs):

    #Set model to training mode
    model.train()

    #Get one batch at a time
    for X, y in train_loader:

        #Forward pass
        #Model makes predictions
        prediction = model(X)

        #Calculate the loss
        loss = loss_fn(prediction, y)

        #Clear old gradients
        optimizer.zero_grad()

        #Backpropagation
        #Calculate gradients
        loss.backward()

        #Update weights
        optimizer.step()

    print("Epoch:", epoch + 1, "Loss:", loss.item())


#Model testing

#model in evaluation mode
model.eval()

correct = 0
total = 0

#No gradients needed during testing
with torch.no_grad():

    for X, y in test_loader:
        prediction = model(X)
        predicted_class = prediction.argmax(1)      #Select the class with the highest score
        correct += (predicted_class == y).sum().item()      #Count correct predictions
        total += y.size(0)      #Count total images


accuracy = correct / total
print("Test Accuracy:", accuracy)

#making one prediction---------

#Names of the 10 FashionMNIST classes
classes = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

image, label = test_data[0]     #taking one image from the test dataset

#predicting
with torch.no_grad():
    output = model(image)
    predicted = output.argmax(1).item()     #Get the class with the highest score


#Display actual and predicted class
print("Actual:", classes[label])
print("Predicted:", classes[predicted])