import torch
from torch import nn

#Example DNA sequences
sequences = [
    "ATGCGTAC",
    "CGTATGCA",
    "TTACGGTA",
    "GGCATGCC",
    "TATACGCG",
    "CCGTAATT"
]

#Labels: 0 = inaccessible, 1 = accessible
labels = torch.tensor([1, 0, 1, 0, 1, 0])

#Convert DNA bases to numbers
base = {"A": 0, "T": 1, "G": 2, "C": 3}

#One-hot encode DNA sequences
X = []

for seq in sequences:
    encoded = torch.zeros(4, len(seq))
    for i, b in enumerate(seq):
        encoded[base[b], i] = 1
    X.append(encoded)
X = torch.stack(X).float()

print("Input shape:", X.shape)

#CNN model
model = nn.Sequential(
    nn.Conv1d(4, 16, kernel_size=3),
    nn.ReLU(),
    nn.MaxPool1d(2),
    nn.Flatten(),
    nn.Linear(16 * 3, 1)
)

#Loss and optimizer
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

#Training
for epoch in range(100):
    prediction = model(X).squeeze()
    loss = loss_fn(prediction, labels.float())
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 20 == 0:
        print("Epoch:", epoch + 1, "Loss:", loss.item())

#Prediction
with torch.no_grad():
    prediction = torch.sigmoid(model(X).squeeze())
    predicted = (prediction > 0.5).int()

print("\nPredicted:", predicted)
print("Actual:   ", labels)