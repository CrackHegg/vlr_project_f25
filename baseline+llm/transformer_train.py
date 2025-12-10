import json
import math
import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# ============================================================
# 1. LOAD JSON
# ============================================================

TRAIN_JSON = "substep_to_step_hashmap.json"
VAL_JSON   = "substep_to_step_hashmap_validate.json"

with open(TRAIN_JSON) as f:
    train_map = json.load(f)

with open(VAL_JSON) as f:
    val_map = json.load(f)


# ============================================================
# 2. CONVERT TO PAIRS
# ============================================================

def flatten(map_data):
    return [(children, step) for step, children in map_data.items()]

train_pairs = flatten(train_map)
val_pairs   = flatten(val_map)


# ============================================================
# 3. BUILD VOCAB
# ============================================================

def tokenize(text):
    return text.lower().replace(",", "").split()

word2idx = {"<pad>": 0, "<unk>": 1}
idx2word = ["<pad>", "<unk>"]

def add_to_vocab(sentence):
    for w in tokenize(sentence):
        if w not in word2idx:
            word2idx[w] = len(word2idx)
            idx2word.append(w)

for children, step in train_pairs:
    for c in children:
        add_to_vocab(c)

VOCAB_SIZE = len(word2idx)


# ============================================================
# 4. LABEL SPACE
# ============================================================

all_steps = sorted({s for _, s in train_pairs})

step2idx = {"<unk_step>": 0}
idx2step = {0: "<unk_step>"}

for i, s in enumerate(all_steps, start=1):
    step2idx[s] = i
    idx2step[i] = s

NUM_CLASSES = len(step2idx)


# ============================================================
# 5. DATASET
# ============================================================

MAX_WORDS = 40

class StepDataset(Dataset):
    def __init__(self, pairs):
        self.data = pairs

    def encode_text(self, text):
        toks = tokenize(text)
        ids = [word2idx.get(t, 1) for t in toks][:MAX_WORDS]
        ids += [0] * (MAX_WORDS - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def __getitem__(self, idx):
        substeps, step = self.data[idx]
        merged = " ".join(substeps)
        X = self.encode_text(merged)
        y = step2idx.get(step, 0)
        return X, torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.data)

train_loader = DataLoader(StepDataset(train_pairs), batch_size=32, shuffle=True)
val_loader   = DataLoader(StepDataset(val_pairs),   batch_size=32, shuffle=False)


# ============================================================
# 6. MODEL
# ============================================================

class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=8, num_layers=4):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos   = nn.Embedding(MAX_WORDS, d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=512,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, NUM_CLASSES)

    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0).repeat(B, 1)
        h = self.embed(x) + self.pos(pos)
        h = self.encoder(h)
        pooled = h.mean(dim=1)
        return self.fc(pooled)


# ============================================================
# 7. TRAIN SETUP
# ============================================================

device = "cuda" if torch.cuda.is_available() else "cpu"
model = TransformerClassifier(VOCAB_SIZE).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.8)

train_acc_history = []
val_acc_history   = []
train_loss_history = []


# ============================================================
# 8. EVALUATION
# ============================================================

def evaluate_train():
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            pred = logits.argmax(1)
            correct += (pred == y).sum().item()
            total   += y.size(0)

    return correct / max(total, 1)


def evaluate_val():
    model.eval()
    correct, total = 0, 0
    examples = []

    with torch.no_grad():
        for X, y in val_loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            pred = logits.argmax(1)

            correct += (pred == y).sum().item()
            total   += y.size(0)

            if len(examples) < 8:
                examples.append((idx2step[int(pred[0])], idx2step[int(y[0])]))

    print("\n=== SAMPLE VAL PREDICTIONS ===")
    for p, t in examples:
        print(f"pred={p} | true={t}")
    print("===============================")

    return correct / max(total, 1)


# ============================================================
# 9. TRAIN LOOP
# ============================================================

EPOCHS = 30

for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = 0
    steps = 0

    for X, y in train_loader:
        X, y = X.to(device), y.to(device)

        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        running_loss += loss.item()
        steps += 1

    scheduler.step()

    avg_train_loss = running_loss / steps
    train_loss_history.append(avg_train_loss)

    train_acc = evaluate_train()
    val_acc   = evaluate_val()

    train_acc_history.append(train_acc)
    val_acc_history.append(val_acc)

    print(f"[Epoch {epoch}/{EPOCHS}] TRAIN_ACC={train_acc:.4f}  VAL_ACC={val_acc:.4f}  LOSS={avg_train_loss:.4f}")


# ============================================================
# 10. PLOT ACCURACY & LOSS
# ============================================================

epochs = range(1, EPOCHS + 1)

plt.figure(figsize=(10, 5))
plt.plot(epochs, train_acc_history, label="Train Accuracy")
plt.plot(epochs, val_acc_history, label="Val Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.grid(True)
plt.legend()
plt.savefig("accuracy_plot.png", dpi=200)
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(epochs, train_loss_history, label="Train Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss Curve")
plt.grid(True)
plt.legend()
plt.savefig("loss_plot.png", dpi=200)
plt.show()

print("Saved accuracy_plot.png and loss_plot.png")


# ============================================================
# 11. SAVE MODEL + MAPPINGS
# ============================================================

torch.save(model.state_dict(), "model_step_classifier.pt")
print("Model saved → model_step_classifier.pt")

# Save all mappings for inference
with open("word2idx.json", "w") as f:
    json.dump(word2idx, f, indent=2)

with open("idx2word.json", "w") as f:
    json.dump(idx2word, f, indent=2)

with open("step2idx.json", "w") as f:
    json.dump(step2idx, f, indent=2)

with open("idx2step.json", "w") as f:
    json.dump(idx2step, f, indent=2)

print("Saved: word2idx.json, idx2word.json, step2idx.json, idx2step.json")
