import torch
import torch.nn as nn
import json

MAX_WORDS = 40

# ============================================================
# LOAD VOCAB & LABELS
# ============================================================

with open("word2idx.json") as f:
    word2idx = json.load(f)

with open("idx2step.json") as f:
    idx2step = json.load(f)
    idx2step = {int(k): v for k, v in idx2step.items()}


def tokenize(text):
    return text.lower().replace(",", "").split()


# ============================================================
# TRANSFORMER CLASSIFIER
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
        self.fc = nn.Linear(d_model, len(idx2step))

    def forward(self, x):
        B, T = x.shape
        pos_ids = torch.arange(T, device=x.device).unsqueeze(0).repeat(B, 1)
        h = self.embed(x) + self.pos(pos_ids)
        h = self.encoder(h)
        pooled = h.mean(dim=1)
        return self.fc(pooled)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

def load_step_classifier(model_path="model_step_classifier.pt"):
    vocab_size = len(word2idx)
    model = TransformerClassifier(vocab_size)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model


# ============================================================
# INFERENCE FUNCTION
# ============================================================

def classify_step(model, text):
    """Predicts final step name from ActionFormer 'action' string."""
    toks = tokenize(text)
    ids = [word2idx.get(t, 1) for t in toks][:MAX_WORDS]
    ids += [0] * (MAX_WORDS - len(ids))

    x = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        logits = model(x)
        pred_id = logits.argmax(1).item()

    return idx2step.get(pred_id, "<unk_step>")
