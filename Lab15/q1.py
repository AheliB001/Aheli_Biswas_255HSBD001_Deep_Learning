import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# 1. Dataset
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

data = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

loader = DataLoader(data, batch_size=32, shuffle=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. CNN feature extractor
cnn = models.resnet18(weights=None)
cnn.fc = nn.Identity()
cnn = cnn.to(device)

# 3. RNN model
rnn = nn.RNN(
    input_size=512,
    hidden_size=128,
    batch_first=True
).to(device)

fc = nn.Linear(128, 10).to(device)

# 4. Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(
    list(cnn.parameters()) +
    list(rnn.parameters()) +
    list(fc.parameters()),
    lr=0.001
)

# 5. Training
for epoch in range(3):
    total_loss = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        # Extract image features
        features = cnn(images)

        # Convert features to a sequence of length 1
        features = features.unsqueeze(1)

        # RNN
        output, hidden = rnn(features)

        # Predict image class
        output = fc(output[:, -1, :])

        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss/len(loader):.4f}")

# 6. Test
cnn.eval()
rnn.eval()
fc.eval()

image, label = data[0]

with torch.no_grad():
    image = image.unsqueeze(0).to(device)
    features = cnn(image).unsqueeze(1)
    output, hidden = rnn(features)
    prediction = fc(output[:, -1, :]).argmax(dim=1).item()

print("Actual:", data.classes[label])
print("Predicted:", data.classes[prediction])