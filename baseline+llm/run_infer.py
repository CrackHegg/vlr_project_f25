import os
import yaml
import torch
import numpy as np
import sys

# Make ActionFormer importable
sys.path.append("actionformer_release")
sys.path.append("actionformer_release/libs")
sys.path.append("actionformer_release/libs/modeling")
sys.path.append("actionformer_release/libs/utils")

from actionformer_release.libs.modeling.meta_archs import PtTransformer

import json

ID_TO_LABEL_PATH = "id_to_label.json"
with open(ID_TO_LABEL_PATH, "r") as f:
    id_to_label = json.load(f)

def get_label_name(label_id):
    # Convert numeric ID to string because JSON keys are strings
    key = str(label_id)
    return id_to_label.get(key, f"UNKNOWN_{label_id}")

# ============================================================
# 1. LOAD CONFIG
# ============================================================
CONFIG = "actionformer_release/configs/locpoint_goalstep_infer.yaml"
CKPT = "ckpt/ego4d_goalstep_9stage_reduced/ego4d_goalstep_custom_2025-12-01 20:42:36/epoch_048.pth.tar"
FEAT_PATH  = "segment_features/002c3b5c-ed86-4af3-99a1-4b497b7c8a86/002c3b5c-ed86-4af3-99a1-4b497b7c8a86_seg0_set_up utensils_feat.npy"

with open(CONFIG, "r") as f:
    cfg = yaml.safe_load(f)

cfg_model = cfg["model"]
cfg_data  = cfg["dataset"]
cfg_test  = cfg["test_cfg"]


# ============================================================
# 2. INSTANTIATE MODEL
# ============================================================
model = PtTransformer(
    backbone_type="convTransformer",
    fpn_type="identity",  # Match training
    
    # ============================================================================
    # MATCH TRAINING CONFIG EXACTLY
    # ============================================================================
    backbone_arch=[2, 2, 8],  # 9-stage
    scale_factor=2,
    
    input_dim=1536,  # Omnivore
    max_seq_len=2304,  # MUST match training
    max_buffer_len_factor=6.0,  # Match training (was 6.0, not 4.0)
    
    n_head=4,  # Match training
    
    # ============================================================================
    # CRITICAL: EXACT WINDOW SIZES FROM TRAINING
    # ============================================================================
    n_mha_win_size=[-1, 19, 19, 19, 19, -1, -1, -1, -1],
    
    # Embedding - MATCH TRAINING
    embd_kernel_size=3,
    embd_dim=512,
    embd_with_ln=True,
    
    # FPN - MATCH TRAINING
    fpn_dim=512,
    fpn_with_ln=True,
    fpn_start_level=0,
    
    # Head - MATCH TRAINING
    head_dim=512,
    head_num_layers=3,
    head_kernel_size=3,
    head_with_ln=True,
    
    # ============================================================================
    # REGRESSION RANGES - MATCH TRAINING
    # ============================================================================
    regression_range=[
        [0, 4],
        [2, 8],
        [4, 16],
        [8, 32],
        [16, 64],
        [32, 128],
        [64, 256],
        [128, 512],
        [256, 10000]
    ],
    
    # Position encoding
    use_abs_pe=True,
    use_rel_pe=False,
    
    # Number of classes
    num_classes=3649,
    
    # Training config
    train_cfg={
        "center_sample": "radius",
        "center_sample_radius": 1.5,
        "loss_weight": 1.0,
        "cls_prior_prob": 0.01,
        "dropout": 0.1,
        "droppath": 0.1,
        "label_smoothing": 0.1,  # Match training
        "head_empty_cls": [],
        "init_loss_norm": 200,  # Match training
    },
    
    # ============================================================================
    # INFERENCE CONFIGURATION (can be different from training)
    # ============================================================================
    test_cfg={
        # # Option 1: Use training test_cfg (safer for consistency)
        # "pre_nms_thresh": 0.01,
        # "pre_nms_topk": 5000,
        # "iou_threshold": 0.1,
        # "min_score": 0.001,
        # "max_seg_num": 2000,
        # "nms_method": "soft",
        # "nms_sigma": 0.5,
        # "multiclass_nms": True,
        # "voting_thresh": 0.75,
        # "duration_thresh": 0.05,
        
        # Option 2: Your stricter settings (uncomment to use)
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

# ============================================================
# 3. LOAD CHECKPOINT (remove "module." prefixes)
# ============================================================
print("\nLoading checkpoint:", CKPT)
ckpt = torch.load(CKPT, map_location="cpu")

state = ckpt.get("state_dict_ema", ckpt.get("state_dict"))

new_state = {}
for k, v in state.items():
    if k.startswith("module."):
        new_state[k[7:]] = v
    else:
        new_state[k] = v

missing, unexpected = model.load_state_dict(new_state, strict=False)
print("Loaded checkpoint ✓")
print("Missing keys:", len(missing))
print("Unexpected keys:", len(unexpected))


# ===========================
# LOAD CHECKPOINT
# ===========================
ckpt = torch.load(CKPT, map_location="cpu")
state_dict = ckpt["state_dict_ema"]
# remove "module." if present
state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

missing, unexpected = model.load_state_dict(state_dict, strict=False)

print("Loaded checkpoint ✓")
print("Missing keys:", len(missing))
print("Unexpected keys:", len(unexpected))

model.eval()


# ===========================
# LOAD FEATURES
# ===========================
feat = np.load(FEAT_PATH)              # (T, C)
feat = torch.from_numpy(feat).float()  # (T, C)

# Convert to (C, T)
feat = feat.permute(1, 0)

# mask = (T,)
mask = torch.zeros((feat.shape[-1],), dtype=torch.bool)
T = feat.shape[-1]   # 6047
# wrap in list
sample = [{
    "feats": feat,                    # (C, T)
    "masks": mask,                    # (T,)
    "video_id": "demo",
    "fps": 30.0,                      # required
    "duration": T * 16/30.0,          # compute from features
    "feat_stride": 16,                # frames
    "feat_num_frames": 32             # frames per feature
}]


with torch.no_grad():
    outputs = model(sample)
res = outputs[0]

segments = res["segments"].cpu().numpy()
scores   = res["scores"].cpu().numpy()
labels   = res["labels"].cpu().numpy()

def sec_to_time_precise(s):
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = s % 60
    return f"{h:02d}:{m:02d}:{sec:05.2f}"

# Combine into tuples
# 1 feature = 16 frames at 30 FPS → 0.533333 seconds
FEAT_STRIDE_SEC = 16 / 30.0

# Pack results into tuples
results = list(zip(segments, scores, labels))

# Sort by start time
results.sort(key=lambda x: x[0][0])   # x[0][0] = segment_start

for i, (seg, score, label_id) in enumerate(results):
    start_idx, end_idx = seg
    label_id = int(label_id)
    label_name = get_label_name(label_id)

    # Convert feature index → real seconds
    real_start = start_idx * FEAT_STRIDE_SEC
    real_end   = end_idx   * FEAT_STRIDE_SEC

    # Convert to human-readable time
    start_t = sec_to_time_precise(real_start)
    end_t   = sec_to_time_precise(real_end)

    print(
        f"{i}: [{start_t} → {end_t}]  "
        f"label={label_id} ({label_name})  "
        f"score={score:.4f}"
    )
