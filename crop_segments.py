import os
import subprocess
import numpy as np

# CONFIG for Omnivore
FPS = 30
STRIDE = 16
SECONDS_PER_FEAT = STRIDE / FPS   # 0.5333333333333

SEGMENTS_ROOT = "extracted_segments"
FEATURE_ROOT = "omnivore_features/v2/omnivore_video_swinl"
OUTPUT_ROOT = "segment_features"

os.makedirs(OUTPUT_ROOT, exist_ok=True)

def get_video_duration(path):
    """Use ffprobe to get duration in seconds."""
    cmd = [
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration", "-of",
        "default=noprint_wrappers=1:nokey=1", path
    ]
    duration = subprocess.check_output(cmd).decode().strip()
    return float(duration)

def crop_features(feats, start_sec, end_sec):
    """Crop omnivore features to the time range."""
    start_idx = int(start_sec / SECONDS_PER_FEAT)
    end_idx   = int(end_sec / SECONDS_PER_FEAT)
    start_idx = max(0, start_idx)
    end_idx   = min(len(feats)-1, end_idx)
    return feats[start_idx : end_idx+1]

def ensure_shape(feats):
    """Ensure feats = [T,1536]."""
    if feats.shape[0] == 1536:  # shape [1536, T]
        feats = feats.T
    return feats

for uid in os.listdir(SEGMENTS_ROOT):
    uid_path = os.path.join(SEGMENTS_ROOT, uid)
    if not os.path.isdir(uid_path):
        continue

    print(f"\n=== Processing UID: {uid} ===")

    # Load big omnivore feature file
    feat_path = os.path.join(FEATURE_ROOT, uid + ".npy")
    if not os.path.exists(feat_path):
        print(f"Skipping {uid}, no omnivore feature file found.")
        continue

    feats = np.load(feat_path)
    feats = ensure_shape(feats)

    # Process each segment video
    for seg_file in sorted(os.listdir(uid_path)):
        if not seg_file.endswith(".mp4"):
            continue

        seg_path = os.path.join(uid_path, seg_file)
        duration = get_video_duration(seg_path)

        print(f"  Segment: {seg_file} | Duration: {duration:.2f} sec")

        # Crop omnivore features to match duration
        seg_feats = crop_features(feats, 0, duration)

        # Save output
        out_dir = os.path.join(OUTPUT_ROOT, uid)
        os.makedirs(out_dir, exist_ok=True)

        out_name = seg_file.replace(".mp4", "_feat.npy")
        out_path = os.path.join(out_dir, out_name)

        np.save(out_path, seg_feats)
        print(f"    → Saved {seg_feats.shape} to {out_path}")
