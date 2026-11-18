import os
import re
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as transforms

from PIL import Image
from collections import Counter
from torch.utils.data import Dataset, DataLoader
from torchvision.models import ResNet18_Weights

# ---------------- CONFIGURATION ----------------

BASE = "/home/ibab/Deep_Learning/Lab19_GAN/data"
IMG_DIR = BASE + "/Flicker8k_Dataset"
CAPTION_FILE = BASE + "/Flickr8k.token.txt"
TRAIN_FILE = BASE + "/Flickr_8k.trainImages.txt"
TEST_FILE = BASE + "/Flickr_8k.testImages.txt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 32
EPOCHS = 5
MAX_IMAGES = 2000
MAX_LEN = 25
EMBED_SIZE = 256
HIDDEN_SIZE = 256

print("Device:", DEVICE)

# ---------------- LOAD CAPTIONS ----------------

captions = {}

with open(CAPTION_FILE, "r") as f:
    for line in f:
        parts = line.strip().split("\t")
        if len(parts) != 2:
            continue

        filename = parts[0].split("#")[0]
        caption = parts[1].lower()
        caption = re.findall(r"[a-z]+", caption)

        if filename not in captions:
            captions[filename] = []

        captions[filename].append(caption)

with open(TRAIN_FILE) as f:
    train_images = [x.strip() for x in f if x.strip()]

train_images = [
    x for x in train_images
    if x in captions and os.path.exists(os.path.join(IMG_DIR, x))
]

random.shuffle(train_images)
train_images = train_images[:MAX_IMAGES]

# ---------------- BUILD VOCABULARY ----------------

counter = Counter()

for img in train_images:
    for caption in captions[img]:
        counter.update(caption)

vocab = {
    "<PAD>": 0,
    "<START>": 1,
    "<END>": 2,
    "<UNK>": 3
}

for word, count in counter.items():
    if count >= 2:
        vocab[word] = len(vocab)

idx_to_word = {v: k for k, v in vocab.items()}
VOCAB_SIZE = len(vocab)

print("Vocabulary size:", VOCAB_SIZE)
print("Training images:", len(train_images))


def encode_caption(words):
    tokens = [vocab["<START>"]]

    for word in words:
        tokens.append(vocab.get(word, vocab["<UNK>"]))

    tokens.append(vocab["<END>"])
    return tokens[:MAX_LEN]


# ---------------- DATASET ----------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


class FlickrDataset(Dataset):

    def __init__(self, image_list):
        self.images = image_list

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        filename = self.images[index]

        image = Image.open(
            os.path.join(IMG_DIR, filename)
        ).convert("RGB")

        image = transform(image)

        caption = random.choice(captions[filename])
        caption = encode_caption(caption)

        caption += [0] * (MAX_LEN - len(caption))

        return image, torch.tensor(caption)


dataset = FlickrDataset(train_images)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2
)

# ---------------- CNN ENCODER ----------------

weights = ResNet18_Weights.DEFAULT
cnn = models.resnet18(weights=weights)

cnn.fc = nn.Identity()
cnn = cnn.to(DEVICE)

for param in cnn.parameters():
    param.requires_grad = False

cnn.eval()


def extract_features(images):
    with torch.no_grad():
        return cnn(images)


# ---------------- GENERATOR ----------------

class Generator(nn.Module):

    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(
            VOCAB_SIZE, EMBED_SIZE, padding_idx=0
        )

        self.init_h = nn.Linear(512, HIDDEN_SIZE)
        self.init_c = nn.Linear(512, HIDDEN_SIZE)

        self.lstm = nn.LSTM(
            EMBED_SIZE, HIDDEN_SIZE, batch_first=True
        )

        self.fc = nn.Linear(HIDDEN_SIZE, VOCAB_SIZE)

    def forward(self, features, captions):

        h = torch.tanh(self.init_h(features)).unsqueeze(0)
        c = torch.tanh(self.init_c(features)).unsqueeze(0)

        embedded = self.embedding(captions)

        output, _ = self.lstm(embedded, (h, c))

        return self.fc(output)

    def generate(self, features):

        h = torch.tanh(self.init_h(features)).unsqueeze(0)
        c = torch.tanh(self.init_c(features)).unsqueeze(0)

        word = torch.tensor(
            [[vocab["<START>"]]], device=DEVICE
        )

        result = []

        for _ in range(MAX_LEN):

            embedded = self.embedding(word)

            output, (h, c) = self.lstm(
                embedded, (h, c)
            )

            logits = self.fc(output[:, -1, :])

            word = logits.argmax(dim=1, keepdim=True)

            token = word.item()

            if token == vocab["<END>"]:
                break

            if token not in [0, 1, 2]:
                result.append(idx_to_word[token])

        return " ".join(result)


# ---------------- DISCRIMINATOR ----------------

class Discriminator(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(512 + EMBED_SIZE, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, features, caption_embedding):

        x = torch.cat(
            [features, caption_embedding], dim=1
        )

        return self.network(x)


# ---------------- INITIALIZE MODELS ----------------

G = Generator().to(DEVICE)
D = Discriminator().to(DEVICE)

g_optimizer = optim.Adam(G.parameters(), lr=0.0002)
d_optimizer = optim.Adam(D.parameters(), lr=0.0002)

criterion = nn.BCEWithLogitsLoss()
caption_loss = nn.CrossEntropyLoss(ignore_index=0)

# ---------------- TRAINING ----------------

for epoch in range(EPOCHS):

    G.train()
    D.train()

    total_g_loss = 0
    total_d_loss = 0

    for images, caps in loader:

        images = images.to(DEVICE)
        caps = caps.to(DEVICE)

        features = extract_features(images)

        inputs = caps[:, :-1]
        targets = caps[:, 1:]

        # ---- Train Discriminator ----

        with torch.no_grad():
            fake_logits = G(features, inputs)
            fake_probs = torch.softmax(fake_logits, dim=-1)

            fake_embeddings = fake_probs @ G.embedding.weight
            fake_embeddings = fake_embeddings.mean(dim=1)

        real_embeddings = G.embedding(caps)

        mask = (caps != 0).float()

        real_embeddings = (
            real_embeddings * mask.unsqueeze(-1)
        ).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)

        real_output = D(features, real_embeddings)
        fake_output = D(features, fake_embeddings)

        real_labels = torch.ones_like(real_output)
        fake_labels = torch.zeros_like(fake_output)

        d_loss = (
            criterion(real_output, real_labels) +
            criterion(fake_output, fake_labels)
        ) / 2

        d_optimizer.zero_grad()
        d_loss.backward()
        d_optimizer.step()

        # ---- Train Generator ----

        for param in D.parameters():
            param.requires_grad = False

        logits = G(features, inputs)

        loss_caption = caption_loss(
            logits.reshape(-1, VOCAB_SIZE),
            targets.reshape(-1)
        )

        probabilities = torch.softmax(logits, dim=-1)

        soft_embeddings = probabilities @ G.embedding.weight
        soft_embeddings = soft_embeddings.mean(dim=1)

        fake_output = D(features, soft_embeddings)

        g_adv_loss = criterion(
            fake_output, torch.ones_like(fake_output)
        )

        g_loss = loss_caption + 0.1 * g_adv_loss

        g_optimizer.zero_grad()
        g_loss.backward()
        g_optimizer.step()

        for param in D.parameters():
            param.requires_grad = True

        total_g_loss += g_loss.item()
        total_d_loss += d_loss.item()

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"G Loss: {total_g_loss/len(loader):.4f} "
        f"D Loss: {total_d_loss/len(loader):.4f}"
    )

# ---------------- SAVE MODELS ----------------

torch.save(G.state_dict(), "generator.pth")
torch.save(D.state_dict(), "discriminator.pth")

print("Training completed!")

# ---------------- TEST IMAGE CAPTIONING ----------------

G.eval()

with open(TEST_FILE) as f:
    test_images = [x.strip() for x in f if x.strip()]

test_image = random.choice([
    x for x in test_images
    if os.path.exists(os.path.join(IMG_DIR, x))
])

image = Image.open(
    os.path.join(IMG_DIR, test_image)
).convert("RGB")

input_tensor = transform(image).unsqueeze(0).to(DEVICE)

with torch.no_grad():
    features = extract_features(input_tensor)
    generated_caption = G.generate(features)

print("\nTest image:", test_image)
print("Generated caption:", generated_caption)

import matplotlib.pyplot as plt

plt.imshow(image)
plt.axis("off")
plt.title(generated_caption)
plt.show()