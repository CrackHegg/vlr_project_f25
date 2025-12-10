import torch
# print(torch.cuda.is_available())
# print(torch.cuda.get_device_name(0))
# print(torch.cuda.memory_summary(device=None, abbreviated=True))
import json
from collections import Counter
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

TRAIN_JSON = r"C:\Users\giftl\OneDrive\Documents\16824\ego_4d\goalstep_train_cooking (1).json"
VAL_JSON = r"C:\Users\giftl\OneDrive\Documents\16824\ego_4d\goalstep_valid.json"

IGNORE_VIDEO_IDS = [
    "94e8fb8f-ecf5-409c-940b-a5c966ea2837",
    "0fcf23a0-fc53-4378-9a99-18c4f109f659",
    "8253ab0b-51ab-4168-8c63-3bb179be485a",
    "35ab724d-5dba-4094-927b-e7bc5ad8cf41",
    "bb2297d3-91b7-4ec4-b39b-cc64694929db",
    "04ac4c40-22fd-42aa-a7f0-ee597ffb7058",
    "3a158275-c4c2-4bde-a186-788341e43ed4",
    "f33dd5b7-ac69-4082-b152-a2db14b3a8cf",
    "47078bd8-6b58-458c-8c34-8d905e21079a",
    "80a88fcb-8f4e-470d-bdff-1907852b49aa",
    "6bb4a311-a05b-413e-879c-1c30809e62d4",
]

MAX_LEN = 128
BATCH_SIZE = 32
EMB_DIM = 128
HIDDEN_DIM = 256
EPOCHS = 40
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def tokenize(text):
    return text.lower().strip().split()


def extract_examples_from_json(path, ignore_ids):
    data = load_json(path)
    videos = data["videos"]
    examples = []
    for v in videos:
        if v["video_uid"] in ignore_ids:
            continue
        for seg in v.get("segments", []):
            children = seg.get("segments", [])
            if not children:
                continue
            child_descs = [c["step_description"] for c in children if c.get("step_description")]
            if not child_descs:
                continue
            parent_label = seg["step_category"]
            input_text = " ".join(child_descs)
            examples.append((input_text, parent_label))
    return examples


def build_vocab(examples, min_freq=1):
    counter = Counter()
    for text, _ in examples:
        tokens = tokenize(text)
        counter.update(tokens)
    word2idx = {"<PAD>": 0, "<UNK>": 1}
    for w, c in counter.items():
        if c >= min_freq:
            word2idx[w] = len(word2idx)
    return word2idx


def encode_text(text, word2idx, max_len):
    tokens = tokenize(text)
    ids = []
    for t in tokens:
        ids.append(word2idx.get(t, word2idx["<UNK>"]))
    if len(ids) > max_len:
        ids = ids[:max_len]
    else:
        ids = ids + [word2idx["<PAD>"]] * (max_len - len(ids))
    return torch.tensor(ids, dtype=torch.long)


class GoalStepDataset(Dataset):
    def __init__(self, examples, word2idx, label2idx, max_len):
        self.inputs = []
        self.labels = []
        for text, label in examples:
            if label not in label2idx:
                continue
            x = encode_text(text, word2idx, max_len)
            y = label2idx[label]
            self.inputs.append(x)
            self.labels.append(y)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], torch.tensor(self.labels[idx], dtype=torch.long)


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_dim, num_classes):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        e = self.emb(x)
        out, (h, c) = self.lstm(e)
        h_last = h[-1]
        logits = self.fc(h_last)
        return logits


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total if total > 0 else 0.0


def eval_model(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += x.size(0)
    return total_loss / total, correct / total if total > 0 else 0.0


def main():
    train_examples = extract_examples_from_json(TRAIN_JSON, set(IGNORE_VIDEO_IDS))
    val_examples = extract_examples_from_json(VAL_JSON, set(IGNORE_VIDEO_IDS))

    word2idx = build_vocab(train_examples, min_freq=1)

    labels = sorted(list({label for _, label in train_examples}))
    label2idx = {lab: i for i, lab in enumerate(labels)}

    train_dataset = GoalStepDataset(train_examples, word2idx, label2idx, MAX_LEN)
    val_dataset = GoalStepDataset(val_examples, word2idx, label2idx, MAX_LEN)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = LSTMClassifier(
        vocab_size=len(word2idx),
        emb_dim=EMB_DIM,
        hidden_dim=HIDDEN_DIM,
        num_classes=len(label2idx),
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = eval_model(model, val_loader, criterion)
        print(
            f"Epoch {epoch}/{EPOCHS} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "word2idx": word2idx,
            "label2idx": label2idx,
            "max_len": MAX_LEN,
        },
        "goalstep_lstm.pt",
    )
    print("Saved model to goalstep_lstm.pt")


if __name__ == "__main__":
    main()
