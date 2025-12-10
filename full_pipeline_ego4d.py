"""
Full pipeline for Ego4D action recognition using ActionFormer.
Runs: omnivore feature extraction → Ego4D goalstep inference → LLM aggregation
"""

import os
import sys
import json
import argparse
import subprocess
import numpy as np
import torch
import yaml
from pathlib import Path

# Add ActionFormer to path
sys.path.append("actionformer_release")
sys.path.append("actionformer_release/libs")
sys.path.append("actionformer_release/libs/modeling")
sys.path.append("actionformer_release/libs/utils")

from actionformer_release.libs.modeling.meta_archs import PtTransformer


def run_command(command, description, check=True):
    """Execute a command and print status."""
    print("\n" + "="*70)
    print(f"STAGE: {description}")
    print("="*70)
    print(f"Command: {' '.join(command)}")
    print("─"*70)
    
    result = subprocess.run(command, capture_output=False)
    
    if check and result.returncode != 0:
        print(f"\n✗ Error: {description} failed with exit code {result.returncode}")
        sys.exit(1)
    
    print(f"\n✓ {description} completed")
    return result.returncode == 0


def check_file_exists(filepath, stage_name):
    """Check if a file exists, exit if not."""
    if not Path(filepath).exists():
        print(f"\n✗ Error: Expected file not created by {stage_name}")
        print(f"  Missing: {filepath}")
        sys.exit(1)
    print(f"✓ Output verified: {Path(filepath).name}")




def load_omnivore_actionformer_model(ckpt_path, config_path, id_to_label_path):
    """Load the omnivore-based ActionFormer model for inference."""
    
    # Load config
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    
    # Load label mapping
    with open(id_to_label_path, "r") as f:
        id_to_label = json.load(f)
    
    # Create model with matching config from training
    model = PtTransformer(
        backbone_type="convTransformer",
        fpn_type="identity",
        
        # Match training config
        backbone_arch=[2, 2, 8],  # 9-stage
        scale_factor=2,
        
        input_dim=1536,  # Omnivore
        max_seq_len=2304,
        max_buffer_len_factor=6.0,
        
        n_head=4,
        n_mha_win_size=[-1, 19, 19, 19, 19, -1, -1, -1, -1],
        
        # Embedding
        embd_kernel_size=3,
        embd_dim=512,
        embd_with_ln=True,
        
        # FPN
        fpn_dim=512,
        fpn_with_ln=True,
        fpn_start_level=0,
        
        # Head
        head_dim=512,
        head_num_layers=3,
        head_kernel_size=3,
        head_with_ln=True,
        
        # Regression ranges
        regression_range=[
            [0, 4], [2, 8], [4, 16], [8, 32], [16, 64],
            [32, 128], [64, 256], [128, 512], [256, 10000]
        ],
        
        # Position encoding
        use_abs_pe=True,
        use_rel_pe=False,
        
        # Number of classes
        num_classes=9348,
        
        # Training config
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
        
        # Inference config - Match training config exactly
        test_cfg={
            "pre_nms_thresh": 0.001,    # Match training config
            "pre_nms_topk": 5000,
            "iou_threshold": 0.1,
            "min_score": 0.001,
            "max_seg_num": 2000,
            "nms_method": "soft",
            "nms_sigma": 0.5,
            "multiclass_nms": True,
            "voting_thresh": 0.75,
            "duration_thresh": 0.05,
        }
    )
    
    # Load checkpoint
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("state_dict_ema", ckpt.get("state_dict"))
    
    # Remove "module." prefix if present
    new_state = {}
    for k, v in state.items():
        if k.startswith("module."):
            new_state[k[7:]] = v
        else:
            new_state[k] = v
    
    missing, unexpected = model.load_state_dict(new_state, strict=False)
    print(f"✓ Checkpoint loaded (missing: {len(missing)}, unexpected: {len(unexpected)})")
    
    model.eval()
    return model, id_to_label


def run_inference_with_sliding_window(model, feat, T, id_to_label, output_json, min_score, max_seq_len, overlap=0.25):
    """Run inference on long videos using sliding windows with overlap."""
    
    FEAT_STRIDE_SEC = 16 / 30.0
    window_size = max_seq_len
    step_size = int(window_size * (1 - overlap))
    
    all_segments = []
    all_scores = []
    all_labels = []
    
    num_windows = (T - window_size) // step_size + 1
    if (T - window_size) % step_size > 0:
        num_windows += 1
    
    print(f"Processing {num_windows} windows (window_size={window_size}, step={step_size}, overlap={overlap*100:.0f}%)")
    
    for i in range(num_windows):
        start_idx = i * step_size
        end_idx = min(start_idx + window_size, T)
        
        # Handle last window - pad if needed
        if end_idx - start_idx < window_size and i == num_windows - 1:
            # For last window, start from the end
            start_idx = T - window_size
            end_idx = T
        
        # Extract window
        feat_window = feat[:, start_idx:end_idx]
        T_window = feat_window.shape[-1]
        duration_window = T_window * FEAT_STRIDE_SEC
        
        print(f"  Window {i+1}/{num_windows}: [{start_idx}:{end_idx}] ({T_window} frames, {duration_window:.1f}s)")
        
        # Create sample
        mask = torch.zeros((T_window,), dtype=torch.bool)
        sample = [{
            "feats": feat_window,
            "masks": mask,
            "video_id": f"demo_window_{i}",
            "fps": 30.0,
            "duration": duration_window,
            "feat_stride": 16,
            "feat_num_frames": 32
        }]
        
        # Run inference
        with torch.no_grad():
            outputs = model(sample)
        
        res = outputs[0]
        segments = res["segments"].cpu().numpy()
        scores = res["scores"].cpu().numpy()
        labels = res["labels"].cpu().numpy()
        
        # Adjust segment times to global video timeline
        # Segments are in seconds relative to the window
        time_offset = start_idx * FEAT_STRIDE_SEC
        segments = segments + time_offset
        
        all_segments.append(segments)
        all_scores.append(scores)
        all_labels.append(labels)
        
        print(f"    Found {len(segments)} detections")
    
    # Concatenate all results
    all_segments = np.concatenate(all_segments, axis=0)
    all_scores = np.concatenate(all_scores, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    print(f"\nTotal detections before NMS: {len(all_segments)}")
    
    # Apply NMS to remove duplicates from overlapping windows
    # Simple NMS: sort by score and remove overlapping detections
    from collections import defaultdict
    
    # Group by label
    label_groups = defaultdict(list)
    for i, (seg, score, label) in enumerate(zip(all_segments, all_scores, all_labels)):
        label_groups[int(label)].append((seg, score, i))
    
    keep_indices = []
    for label_id, detections in label_groups.items():
        # Sort by score descending
        detections.sort(key=lambda x: x[1], reverse=True)
        
        kept = []
        for seg, score, idx in detections:
            # Check IoU with already kept detections
            overlap = False
            for kept_seg, _, _ in kept:
                iou = compute_iou(seg, kept_seg)
                if iou > 0.5:  # IoU threshold
                    overlap = True
                    break
            
            if not overlap:
                kept.append((seg, score, idx))
                keep_indices.append(idx)
    
    # Filter results
    segments = all_segments[keep_indices]
    scores = all_scores[keep_indices]
    labels = all_labels[keep_indices]
    
    print(f"Detections after NMS: {len(segments)}")
    
    # Now filter by score and save
    duration = T * FEAT_STRIDE_SEC
    print(f"\nDEBUG: Model output")
    print(f"  Segments shape: {segments.shape}")
    print(f"  Scores range: [{scores.min():.4f}, {scores.max():.4f}]")
    print(f"  Segment time range (already in seconds): [{segments[:, 0].min():.2f}s, {segments[:, 1].max():.2f}s]")
    print(f"  Expected video duration: {duration:.2f}s")
    print(f"  Detections covering full video: {segments[:, 1].max() >= duration * 0.9}")
    
    # Filter by score and prepare output
    actions = []
    for seg, score, label_id in zip(segments, scores, labels):
        if score < min_score:
            continue
            
        start_time, end_time = seg  # Already in seconds
        label_id = int(label_id)
        label_name = id_to_label.get(str(label_id), f"UNKNOWN_{label_id}")
        
        actions.append({
            "action": label_name,
            "start": float(start_time),
            "stop": float(end_time),
            "score": float(score)
        })
    
    # Sort by start time
    actions.sort(key=lambda x: x["start"])
    
    # Save to JSON
    with open(output_json, 'w') as f:
        json.dump(actions, f, indent=2)
    
    print(f"✓ Found {len(actions)} actions (min_score={min_score})")
    print(f"✓ Saved to: {output_json}")
    
    return actions


def compute_iou(seg1, seg2):
    """Compute Intersection over Union for two segments."""
    start1, end1 = seg1
    start2, end2 = seg2
    
    intersection = max(0, min(end1, end2) - max(start1, start2))
    union = (end1 - start1) + (end2 - start2) - intersection
    
    if union == 0:
        return 0
    return intersection / union


def run_inference_on_omnivore_features(model, feat_path, id_to_label, output_json, min_score=0.3, max_seq_len=2304):
    """Run ActionFormer inference on omnivore features.
    
    For videos longer than max_seq_len, uses a sliding window approach with overlap.
    """
    
    print(f"\nRunning inference on: {feat_path}")
    
    # Load features
    feat = np.load(feat_path)  # (T, C)
    print(f"Original features shape: {feat.shape}")
    
    feat = torch.from_numpy(feat).float()
    feat = feat.permute(1, 0)  # (C, T)
    
    T = feat.shape[-1]
    duration = T * 16 / 30.0
    print(f"Feature tensor shape: (C={feat.shape[0]}, T={T})")
    print(f"Video duration: {duration:.2f} seconds ({duration/60:.2f} minutes)")
    print(f"Model max_seq_len: {max_seq_len}")
    
    # Check if we need to chunk the video
    if T > max_seq_len:
        print(f"⚠ Video too long ({T} > {max_seq_len}), using sliding window approach")
        return run_inference_with_sliding_window(model, feat, T, id_to_label, output_json, min_score, max_seq_len)
    
    # Normal inference for short videos
    mask = torch.zeros((T,), dtype=torch.bool)
    
    # Prepare sample
    sample = [{
        "feats": feat,
        "masks": mask,
        "video_id": "demo",
        "fps": 30.0,
        "duration": duration,
        "feat_stride": 16,
        "feat_num_frames": 32
    }]
    
    print(f"Sample duration passed to model: {duration:.2f}s")
    
    # Run inference
    with torch.no_grad():
        outputs = model(sample)
    
    res = outputs[0]
    segments = res["segments"].cpu().numpy()
    scores = res["scores"].cpu().numpy()
    labels = res["labels"].cpu().numpy()
    
    print(f"\nDEBUG: Model output")
    print(f"  Segments shape: {segments.shape}")
    print(f"  Scores range: [{scores.min():.4f}, {scores.max():.4f}]")
    print(f"  Segment time range (already in seconds): [{segments[:, 0].min():.2f}s, {segments[:, 1].max():.2f}s]")
    print(f"  Expected video duration: {duration:.2f}s")
    print(f"  Detections covering full video: {segments[:, 1].max() >= duration * 0.9}")
    
    # Segments are already in seconds after model postprocessing
    
    # Filter by score and prepare output
    actions = []
    for seg, score, label_id in zip(segments, scores, labels):
        if score < min_score:
            continue
            
        start_time, end_time = seg  # Already in seconds
        label_id = int(label_id)
        label_name = id_to_label.get(str(label_id), f"UNKNOWN_{label_id}")
        
        actions.append({
            "action": label_name,
            "start": float(start_time),
            "stop": float(end_time),
            "score": float(score)
        })
    
    # Sort by start time
    actions.sort(key=lambda x: x["start"])
    
    # Save to JSON
    with open(output_json, 'w') as f:
        json.dump(actions, f, indent=2)
    
    print(f"✓ Found {len(actions)} actions (min_score={min_score})")
    print(f"✓ Saved to: {output_json}")
    
    return actions


def main():
    parser = argparse.ArgumentParser(
        description="Full pipeline for Ego4D action recognition with Omnivore features"
    )
    parser.add_argument(
        '--video_uid',
        type=str,
        required=True,
        help='Video UID to process'
    )
    parser.add_argument(
        '--video_path',
        type=str,
        default=None,
        help='Full path to video file (if not using default structure)'
    )
    parser.add_argument(
        '--omnivore_features_dir',
        type=str,
        default='/home/ubuntu/actionformer/omnivore_features/v2/omnivore_video_swinl',
        help='Directory containing omnivore features'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='/home/ubuntu/actionformer/pipeline_outputs',
        help='Base output directory'
    )
    parser.add_argument(
        '--min_score',
        type=float,
        default=0.3,
        help='Minimum confidence score for detections'
    )
    parser.add_argument(
        '--model_ckpt',
        type=str,
        default='/home/ubuntu/actionformer/ckpt/ego4d_goalstep_9stage/ego4d_goalstep_custom_2025-11-27 20:00:11/epoch_048.pth.tar',
        help='Path to ActionFormer checkpoint'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='/home/ubuntu/actionformer/actionformer_release/configs/ego4d_goalstep_custom.yaml',
        help='Path to config file'
    )
    parser.add_argument(
        '--id_to_label',
        type=str,
        default='/home/ubuntu/actionformer/id_to_label.json',
        help='Path to id_to_label.json mapping'
    )
    parser.add_argument(
        '--skip_feature_check',
        action='store_true',
        help='Skip checking if omnivore features exist (assume they are already extracted)'
    )
    
    args = parser.parse_args()
    
    video_uid = args.video_uid
    omnivore_features_dir = Path(args.omnivore_features_dir)
    output_base = Path(args.output_dir)
    
    # Create output directory structure
    video_output_dir = output_base / video_uid
    detections_dir = video_output_dir / "detections"
    final_dir = video_output_dir / "final"
    
    detections_dir.mkdir(parents=True, exist_ok=True)
    final_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*70)
    print("EGO4D ACTION RECOGNITION PIPELINE (OMNIVORE + ACTIONFORMER)")
    print("="*70)
    print(f"Video UID: {video_uid}")
    print(f"Omnivore features dir: {omnivore_features_dir}")
    print(f"Output directory: {video_output_dir}")
    print(f"Model checkpoint: {args.model_ckpt}")
    print(f"Min confidence: {args.min_score}")
    print("="*70)
    
    # Stage 1: Check if omnivore features exist
    feature_file = omnivore_features_dir / f"{video_uid}.npy"
    
    if not feature_file.exists():
        if args.skip_feature_check:
            print(f"\n✗ Error: Omnivore features not found at {feature_file}")
            print("Please extract omnivore features first using extract_omnivore_features.py")
            sys.exit(1)
        else:
            print(f"\n⚠ Omnivore features not found at {feature_file}")
            if args.video_path:
                print(f"Attempting to extract features from {args.video_path}...")
                # This would require the omnivore extraction script
                print("✗ Error: Feature extraction not implemented in this pipeline")
                print("Please extract omnivore features first using extract_omnivore_features.py")
                sys.exit(1)
            else:
                print("✗ Error: No video_path provided for feature extraction")
                sys.exit(1)
    else:
        print(f"\n✓ Omnivore features found: {feature_file.name}")
    
    # Stage 2: Load ActionFormer model
    print("\n" + "="*70)
    print("STAGE 2: Loading ActionFormer Model")
    print("="*70)
    
    model, id_to_label = load_omnivore_actionformer_model(
        args.model_ckpt,
        args.config,
        args.id_to_label
    )
    
    # Stage 3: Run Inference
    print("\n" + "="*70)
    print("STAGE 3: Running ActionFormer Inference")
    print("="*70)
    
    actions_file = detections_dir / f"{video_uid}_actions.json"
    
    actions = run_inference_on_omnivore_features(
        model,
        feature_file,
        id_to_label,
        actions_file,
        min_score=args.min_score
    )
    
    check_file_exists(actions_file, "ActionFormer inference")
    
    # Stage 4: LLM Hierarchical Aggregation
    print("\n" + "="*70)
    print("STAGE 4: LLM Hierarchical Aggregation")
    print("="*70)
    
    final_output = final_dir / f"{video_uid}_hierarchical_actions.json"
    
    run_command(
        [
            "python", "/home/ubuntu/actionformer/prompt_pipeline.py",
            "--json_file", str(actions_file),
            "--output", str(final_output)
        ],
        "LLM Hierarchical Aggregation"
    )
    check_file_exists(final_output, "LLM aggregation")
    
    # Summary
    print("\n" + "="*70)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("="*70)
    print(f"Video: {video_uid}")
    print(f"\nOutputs:")
    print(f"  Features: {feature_file}")
    print(f"  Detections: {actions_file} ({len(actions)} actions)")
    print(f"  Final: {final_output}")
    print("="*70)


if __name__ == '__main__':
    main()
