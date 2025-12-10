import os
import re
import json
import av
import numpy as np
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

# ============================================================
# PATHS
# ============================================================

ROOT = Path("extracted_segments")
OUT_DIR = Path("omnivore_features_flat")
OUT_DIR.mkdir(exist_ok=True)

LABEL_MAP_FILE = Path("id_to_label.json")

WINDOW = 32
STRIDE = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# LABEL MAP COLLECTION
# ============================================================

label_to_id = {}
id_to_label = {}
next_label_id = 0

def extract_label(filename):
    base = filename.replace(".mp4", "")
    parts = re.split(r"_seg[0-9]+_", base)
    if len(parts) >= 2:
        label = parts[1]
    else:
        label = base
    return label.replace(" ", "_")

def get_label_id(label):
    global next_label_id
    if label not in label_to_id:
        label_to_id[label] = next_label_id
        id_to_label[str(next_label_id)] = label
        next_label_id += 1
    return label_to_id[label]

# ============================================================
# LOAD OMNIVORE (Swin-L, IN21k)
# ============================================================

print("Loading Omnivore Swin-L IN21K…")
model = torch.hub.load(
    "facebookresearch/omnivore:main",
    "omnivore_swinL_imagenet21k",
    pretrained=True
)
model = model.to(DEVICE).eval()

# ============================================================
# PREPROCESSOR
# ============================================================

def preprocess_frame(frame):
    frame = torch.tensor(frame).float() / 255.0
    frame = frame.permute(2,0,1)  # (H,W,3) → (3,H,W)

    frame = frame.unsqueeze(0)
    frame = F.interpolate(frame, size=256, mode="bilinear", align_corners=False)
    frame = frame[:, :, 16:240, 16:240]

    mean = torch.tensor([0.45, 0.45, 0.45], device=frame.device).view(1,3,1,1)
    std  = torch.tensor([0.225, 0.225, 0.225], device=frame.device).view(1,3,1,1)

    frame = (frame - mean) / std
    return frame.squeeze(0)

# ============================================================
# STREAM FRAMES USING PYAV
# ============================================================

def stream_frames_pyav(video_path):
    try:
        container = av.open(str(video_path))
    except Exception as e:
        print(f"[DECODE ERROR] {video_path}: {e}")
        return

    for frame in container.decode(video=0):
        yield frame.to_ndarray(format="rgb24")

    container.close()

# ============================================================
# FEATURE EXTRACTION (STREAMING)
# ============================================================

def extract_features(video_path):
    frames = []
    features = []

    # iterate over frames one by one
    for frame in stream_frames_pyav(video_path):
        frames.append(frame)

        # keep only needed frames for sliding window
        if len(frames) > WINDOW:
            frames.pop(0)

        # if enough frames for a full window, process it
        if len(frames) == WINDOW and ((len(features) == 0) or ((len(features)*STRIDE) <= len(frames))):
            proc = torch.stack([preprocess_frame(f) for f in frames])  # (32,3,224,224)
            inp  = proc.permute(1,0,2,3).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                out = model(inp, input_type="video")  # (1,C)
                features.append(out.cpu())

    if not features:
        return None

    return torch.cat(features)

# ============================================================
# MAIN SCRIPT
# ============================================================

if __name__ == "__main__":
    clips = sorted(ROOT.rglob("*.mp4"))
    print(f"Found {len(clips)} clips.")

    for clip in tqdm(clips, desc="Extracting"):
        filename = clip.name
        label = extract_label(filename)
        label_id = get_label_id(label)

        out_path = OUT_DIR / f"{label_id}_{label}_{filename}.pt"
        if out_path.exists():
            continue

        feats = extract_features(clip)
        if feats is None:
            print(f"[SKIP] {clip}")
            continue

        torch.save({
            "path": str(clip),
            "filename": filename,
            "label": label,
            "label_id": label_id,
            "features": feats
        }, out_path)

    with open(LABEL_MAP_FILE, "w") as f:
        json.dump(id_to_label, f, indent=2)

    print("\nDONE!")
    print(f"Saved to: {OUT_DIR}")
    print(f"Label map: {LABEL_MAP_FILE}")
