#!/usr/bin/env python3
"""
Full pipeline:
Omnivore → ActionFormer → top-K substeps → Transformer step classifier

Fixes:
- Supports LIST-INPUT transformer
- FIXES ActionFormer stride assertion (pads features to next stride multiple)
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn

# ------------------------------------------------------------
# IMPORT ACTIONFORMER
# ------------------------------------------------------------
sys.path.append("actionformer_release")
sys.path.append("actionformer_release/libs")
sys.path.append("actionformer_release/libs/modeling")
sys.path.append("actionformer_release/libs/utils")

from actionformer_release.libs.modeling.meta_archs import PtTransformer


# ------------------------------------------------------------
# TRANSFORMER VOCAB & LABEL SPACE
# ------------------------------------------------------------

MAX_WORDS = 40

def load_vocab():
    with open("word2idx.json") as f:
        word2idx = json.load(f)
    with open("idx2step.json") as f:
        raw = json.load(f)
    idx2step = {int(k): v for k, v in raw.items()}
    return word2idx, idx2step


def tokenize(s):
    return s.lower().replace(",", "").split()


# ------------------------------------------------------------
# TRANSFORMER CLASSIFIER (same as training)
# ------------------------------------------------------------

class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, num_classes, d_model=256, nhead=8, num_layers=4):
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
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        B, T = x.shape
        pos_ids = torch.arange(T, device=x.device).unsqueeze(0).repeat(B, 1)
        h = self.embed(x) + self.pos(pos_ids)
        h = self.encoder(h)
        pooled = h.mean(dim=1)
        return self.fc(pooled)


def load_step_classifier():
    word2idx, idx2step = load_vocab()
    vocab_size = len(word2idx)
    num_classes = len(idx2step)

    model = TransformerClassifier(vocab_size, num_classes)
    model.load_state_dict(torch.load("model_step_classifier.pt", map_location="cpu"))
    model.eval()
    return model, word2idx, idx2step


# ------------------------------------------------------------
# TRANSFORMER INFERENCE (LIST OF SUBSTEPS)
# ------------------------------------------------------------

def transformer_predict(model, word2idx, idx2step, substeps):
    """
    substeps: ["add wood", "boil water", ...]
    """
    merged = " ".join(substeps)
    toks = tokenize(merged)

    ids = [word2idx.get(t, 1) for t in toks][:MAX_WORDS]
    ids += [0] * (MAX_WORDS - len(ids))
    x = torch.tensor([ids], dtype=torch.long)

    with torch.no_grad():
        logits = model(x)
        pred = logits.argmax(1).item()

    return idx2step.get(pred, "<unk_step>")


# ------------------------------------------------------------
# PARSE FILENAMES
# ------------------------------------------------------------

def parse_filename(name):
    #  uid_seg3_cut onion_feat.npy
    name = name.replace(".npy", "").replace("_feat", "")
    if "_seg" not in name:
        return None
    base, rest = name.split("_seg", 1)
    seg_num, gt = rest.split("_", 1)
    return {
        "video_uid": base,
        "seg_number": seg_num,
        "ground_truth": gt,
        "filename": name
    }


# ------------------------------------------------------------
# FIX: Guarantee T % STRIDE == 0 (ActionFormer requirement)
# ------------------------------------------------------------

AF_STRIDE = 512   # final temporal stride of convTransformer 9-stage

def pad_to_stride(feature):
    """
    feature: (T, 1536)
    Pads temporal dimension T so T % 512 == 0.
    """
    T, C = feature.shape
    remain = T % AF_STRIDE
    if remain == 0:
        return feature

    pad = AF_STRIDE - remain
    pad_block = np.zeros((pad, C), dtype=feature.dtype)
    fixed = np.concatenate([feature, pad_block], axis=0)

    return fixed


# ------------------------------------------------------------
# RUN ACTIONFORMER (after padding)
# ------------------------------------------------------------

def run_actionformer(model, feature):
    """
    feature: (T, 1536)
    returns list of dicts: [{'label': int, 'score': float}]
    """

    feature = pad_to_stride(feature)          # FIXED
    feat = torch.from_numpy(feature).float()  # (T, C)
    feat = feat.permute(1, 0)                 # (C, T)
    T = feat.shape[-1]

    mask = torch.zeros((T,), dtype=torch.bool)
    duration = T * (16 / 30.0)

    sample = [{
        "feats": feat,
        "masks": mask,
        "video_id": "seg",
        "fps": 30.0,
        "duration": duration,
        "feat_stride": 16,
        "feat_num_frames": 32,
    }]

    model.eval()
    with torch.no_grad():
        out = model(sample)

    if len(out) == 0:
        return []

    r = out[0]
    scores = r["scores"].cpu().numpy()
    labels = r["labels"].cpu().numpy()

    return [{"label": int(l), "score": float(s)} for s, l in zip(scores, labels)]


# ------------------------------------------------------------
# VERB/OBJECT SPLIT
# ------------------------------------------------------------

def split_action(s):
    parts = s.split(" ", 1)
    v = parts[0] if len(parts) > 0 else ""
    o = parts[1] if len(parts) > 1 else ""
    return v, o


# ------------------------------------------------------------
# MAIN PIPELINE
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--id_to_label", required=True)
    parser.add_argument("--output", default="transformer_eval.json")
    parser.add_argument("--top_k", type=int, default=6)
    parser.add_argument("--score_thresh", type=float, default=0.03)
    args = parser.parse_args()

    # Load Transformer
    step_model, word2idx, idx2step = load_step_classifier()

    # Load training label map
    with open(args.id_to_label) as f:
        id_to_label = json.load(f)

    # --------------------------------------------------------
    # Build ActionFormer (MATCH training)
    # --------------------------------------------------------
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state = ckpt.get("state_dict_ema", ckpt.get("state_dict"))

    af = PtTransformer(
        backbone_type="convTransformer", fpn_type="identity",

        backbone_arch=[2,2,8],
        scale_factor=2,
        input_dim=1536,
        max_seq_len=2304,
        max_buffer_len_factor=6.0,

        n_head=4,
        n_mha_win_size=[-1,19,19,19,19,-1,-1,-1,-1],

        embd_kernel_size=3, embd_dim=512, embd_with_ln=True,
        fpn_dim=512,     fpn_with_ln=True, fpn_start_level=0,
        head_dim=512,    head_num_layers=3,
        head_kernel_size=3, head_with_ln=True,

        regression_range=[
            [0,4],[2,8],[4,16],[8,32],
            [16,64],[32,128],[64,256],
            [128,512],[256,10000]
        ],

        use_abs_pe=True,
        use_rel_pe=False,

        num_classes=3649,

        train_cfg={
            "center_sample": "radius",
            "center_sample_radius": 1.5,
            "loss_weight": 1.0,
            "cls_prior_prob": 0.01,
            "dropout": 0.1,
            "droppath": 0.1,
            "label_smoothing": 0.1,
            "head_empty_cls": [],
            "init_loss_norm": 200,
        },

        test_cfg={
            "pre_nms_thresh": 0.10,
            "pre_nms_topk": 80,
            "iou_threshold": 0.7,
            "min_score": 0.3,
            "max_seg_num": 50,
            "nms_method": "soft",
            "nms_sigma": 0.5,
            "multiclass_nms": True,
            "voting_thresh": 0.95,
            "duration_thresh": 0.0,
        }
    )

    # remove module.
    clean = {k.replace("module.", ""): v for k, v in state.items()}
    af.load_state_dict(clean, strict=False)
    af.eval()

    # --------------------------------------------------------
    # Discover all segments
    # --------------------------------------------------------
    segs = []
    root = Path(args.features_dir)
    for d in root.iterdir():
        if d.is_dir():
            for f in d.glob("*_feat.npy"):
                segs.append(f)

    print(f"Found {len(segs)} segments")

    results = []
    correct = 0

    for f in segs:
        info = parse_filename(f.name)
        if info is None:
            continue

        gt = info["ground_truth"]
        print(f"\nProcessing {f.name} | GT = {gt}")

        feat = np.load(f)
        try:
            preds = run_actionformer(af, feat)
        except Exception as e:
            print(f"  ⚠️ Skipping segment due to ActionFormer error: {e}")
            continue


        preds = sorted(preds, key=lambda x: x["score"], reverse=True)
        preds = [p for p in preds if p["score"] >= args.score_thresh]

        # Convert to list of substep strings
        substeps = []
        for p in preds[:args.top_k]:
            substeps.append(id_to_label.get(str(p["label"]), f"unk_{p['label']}"))

        step_pred = transformer_predict(step_model, word2idx, idx2step, substeps)

        gt_v, gt_o = split_action(gt)
        pr_v, pr_o = split_action(step_pred)
        ok = (gt_v == pr_v) and (gt_o == pr_o)
        if ok:
            correct += 1

        results.append({
            "file": f.name,
            "ground_truth": gt,
            "predicted": step_pred,
            "substeps_used": substeps,
            "correct": ok
        })

    summary = {
        "total": len(results),
        "correct": correct,
        "accuracy": correct / max(1, len(results)),
        "results": results
    }

    with open(args.output, "w") as w:
        json.dump(summary, w, indent=2)

    print("\nSaved:", args.output)
    print(f"Combined accuracy = {summary['accuracy']:.2%}")


if __name__ == "__main__":
    main()
