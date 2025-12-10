"""Quick test to debug ActionFormer inference."""

import sys
import torch
import numpy as np
import json

sys.path.append("actionformer_release/libs")
from actionformer_release.libs.modeling import make_meta_arch

# Load features
feat_path = "/home/ubuntu/actionformer/omnivore_features/v2/omnivore_video_swinl/b69e598c-a6e5-4830-bb8d-15b77e0a6154.npy"
feat = np.load(feat_path)
print(f"Loaded features: {feat.shape}")

# Convert to tensor
feat_tensor = torch.from_numpy(feat).float().permute(1, 0)  # (C, T)
print(f"Feature tensor shape: {feat_tensor.shape}")

T = feat_tensor.shape[-1]
mask = torch.zeros((T,), dtype=torch.bool)

# Create sample
sample = [{
    "feats": feat_tensor,
    "masks": mask,
    "video_id": "demo",
    "fps": 30.0,
    "duration": T * 16 / 30.0,
    "feat_stride": 16,
    "feat_num_frames": 32
}]

print(f"\nSample created:")
print(f"  Duration: {sample[0]['duration']:.2f}s")
print(f"  FPS: {sample[0]['fps']}")
print(f"  Feat stride: {sample[0]['feat_stride']}")

# Load checkpoint
ckpt_path = "/home/ubuntu/actionformer/ckpt/ego4d_goalstep_9stage/ego4d_goalstep_custom_2025-11-27 20:00:11/epoch_048.pth.tar"
print(f"\nLoading checkpoint: {ckpt_path}")
ckpt = torch.load(ckpt_path, map_location="cpu")

# Check what keys are in the checkpoint
print(f"\nCheckpoint keys: {list(ckpt.keys())}")

# Get state dict
if "state_dict_ema" in ckpt:
    state = ckpt["state_dict_ema"]
    print("Using state_dict_ema")
elif "state_dict" in ckpt:
    state = ckpt["state_dict"]
    print("Using state_dict")
else:
    print("ERROR: No state_dict found!")
    sys.exit(1)

# Check a few keys
print(f"\nSample state dict keys:")
for i, k in enumerate(list(state.keys())[:10]):
    print(f"  {k}: {state[k].shape}")

# Check for model config in checkpoint
if "config" in ckpt:
    print(f"\nCheckpoint config:")
    print(ckpt["config"])

print("\n" + "="*70)
print("Checkpoint loaded successfully!")
print("="*70)
