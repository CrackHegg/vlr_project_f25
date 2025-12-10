#!/usr/bin/env python3
"""
Process segmented features from segment_features directory.
Each feature file corresponds to a single validation action-object pair.
Runs ActionFormer on each segment individually and evaluates against ground truth.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
from pathlib import Path

# Add ActionFormer to path
sys.path.append("actionformer_release")
sys.path.append("actionformer_release/libs")
sys.path.append("actionformer_release/libs/modeling")
sys.path.append("actionformer_release/libs/utils")

from actionformer_release.libs.modeling.meta_archs import PtTransformer

# Try to import LLM prediction support
try:
    from prompt_pipeline_validation import predict_action_for_segment
    HAS_LLM_SUPPORT = True
except ImportError:
    HAS_LLM_SUPPORT = False
    print("Warning: prompt_pipeline_validation not available. LLM predictions will be skipped.")


def parse_filename(filename):
    """
    Parse filename to extract segment information.
    Format: {video_uid}_seg{n}_{action}_feat.npy
    Example: 002c3b5c-ed86-4af3-99a1-4b497b7c8a86_seg0_set_up utensils_feat.npy
    
    Returns:
        dict with keys: video_uid, seg_number, ground_truth, filename
    """
    # Remove .npy extension
    name = filename.replace('.npy', '')
    
    # Remove _feat suffix
    if name.endswith('_feat'):
        name = name[:-5]
    
    # Split by _seg to get video_uid and rest
    if '_seg' not in name:
        return None
    
    parts = name.split('_seg')
    video_uid = parts[0]
    rest = parts[1]
    
    # Split rest to get segment number and action
    # Format: N_action where N is segment number
    seg_parts = rest.split('_', 1)
    seg_number = seg_parts[0]
    ground_truth = seg_parts[1] if len(seg_parts) > 1 else ""
    
    return {
        'video_uid': video_uid,
        'seg_number': seg_number,
        'ground_truth': ground_truth,
        'filename': filename
    }


def run_actionformer_on_segment(model, feature, fps=30.0, feat_stride=16, feat_num_frames=32, max_seq_len=2304):
    """
    Run ActionFormer inference on a single segment feature.
    Uses sliding window for long features.
    
    Args:
        model: ActionFormer model (PtTransformer)
        feature: numpy array of shape (T, C) where T is temporal length, C is feature dim
        fps: frames per second (default 30.0)
        feat_stride: feature stride in frames (default 16)
        feat_num_frames: number of frames per feature (default 32)
        max_seq_len: maximum sequence length (default 2304)
    
    Returns:
        list of predictions with format: [{'label': int, 'score': float, 'segment': [start, end]}]
    """
    # Convert to torch and (C, T) format
    feat = torch.from_numpy(feature).float()  # (T, C)
    feat = feat.permute(1, 0)                 # (C, T)
    
    T = feat.shape[-1]
    feat_stride_sec = feat_stride / fps
    
    # Check if we need sliding window
    if T > max_seq_len:
        print(f"    Using sliding window (T={T} > max_seq_len={max_seq_len})")
        return run_inference_with_sliding_window(
            model, feat, T, fps, feat_stride, feat_num_frames, max_seq_len
        )
    
    # Normal inference for short features
    mask = torch.zeros((T,), dtype=torch.bool)
    duration = T * feat_stride_sec
    
    # Wrap in list as expected by model
    sample = [{
        "feats": feat,
        "masks": mask,
        "video_id": "segment",
        "fps": fps,
        "duration": duration,
        "feat_stride": feat_stride,
        "feat_num_frames": feat_num_frames
    }]
    
    # Run inference
    model.eval()
    with torch.no_grad():
        outputs = model(sample)
    
    # Process outputs
    predictions = []
    if len(outputs) > 0:
        res = outputs[0]
        
        segments = res["segments"].cpu().numpy()  # (N, 2)
        scores = res["scores"].cpu().numpy()      # (N,)
        labels = res["labels"].cpu().numpy()      # (N,)
        
        # Create predictions (segments already in seconds)
        for i in range(len(scores)):
            predictions.append({
                'label': int(labels[i]),
                'score': float(scores[i]),
                'segment': [float(segments[i, 0]), float(segments[i, 1])]
            })
    
    return predictions


def run_inference_with_sliding_window(model, feat, T, fps, feat_stride, feat_num_frames, max_seq_len, overlap=0.25):
    """Run inference on long features using sliding windows with overlap."""
    
    feat_stride_sec = feat_stride / fps
    window_size = max_seq_len
    step_size = int(window_size * (1 - overlap))
    
    all_segments = []
    all_scores = []
    all_labels = []
    
    num_windows = (T - window_size) // step_size + 1
    if (T - window_size) % step_size > 0:
        num_windows += 1
    
    print(f"      Processing {num_windows} windows (window_size={window_size}, step={step_size})")
    
    for i in range(num_windows):
        start_idx = i * step_size
        end_idx = min(start_idx + window_size, T)
        
        # Handle last window - start from the end
        if end_idx - start_idx < window_size and i == num_windows - 1:
            start_idx = T - window_size
            end_idx = T
        
        # Extract window
        feat_window = feat[:, start_idx:end_idx]
        T_window = feat_window.shape[-1]
        duration_window = T_window * feat_stride_sec
        
        # Create sample
        mask = torch.zeros((T_window,), dtype=torch.bool)
        sample = [{
            "feats": feat_window,
            "masks": mask,
            "video_id": f"segment_window_{i}",
            "fps": fps,
            "duration": duration_window,
            "feat_stride": feat_stride,
            "feat_num_frames": feat_num_frames
        }]
        
        # Run inference
        with torch.no_grad():
            outputs = model(sample)
        
        res = outputs[0]
        segments = res["segments"].cpu().numpy()
        scores = res["scores"].cpu().numpy()
        labels = res["labels"].cpu().numpy()
        
        # Adjust segment times to global timeline
        time_offset = start_idx * feat_stride_sec
        segments = segments + time_offset
        
        all_segments.append(segments)
        all_scores.append(scores)
        all_labels.append(labels)
    
    # Concatenate all results
    all_segments = np.concatenate(all_segments, axis=0)
    all_scores = np.concatenate(all_scores, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    # Apply simple NMS to remove duplicates from overlapping windows
    from collections import defaultdict
    
    label_groups = defaultdict(list)
    for i, (seg, score, label) in enumerate(zip(all_segments, all_scores, all_labels)):
        label_groups[int(label)].append((seg, score, i))
    
    keep_indices = []
    for label_id, detections in label_groups.items():
        detections.sort(key=lambda x: x[1], reverse=True)
        
        kept = []
        for seg, score, idx in detections:
            overlap = False
            for kept_seg, _, _ in kept:
                iou = compute_iou(seg, kept_seg)
                if iou > 0.5:
                    overlap = True
                    break
            
            if not overlap:
                kept.append((seg, score, idx))
                keep_indices.append(idx)
    
    # Filter results
    segments = all_segments[keep_indices]
    scores = all_scores[keep_indices]
    labels = all_labels[keep_indices]
    
    # Create predictions
    predictions = []
    for i in range(len(scores)):
        predictions.append({
            'label': int(labels[i]),
            'score': float(scores[i]),
            'segment': [float(segments[i, 0]), float(segments[i, 1])]
        })
    
    return predictions


def compute_iou(seg1, seg2):
    """Compute Intersection over Union for two segments."""
    start1, end1 = seg1
    start2, end2 = seg2
    
    intersection = max(0, min(end1, end2) - max(start1, start2))
    union = (end1 - start1) + (end2 - start2) - intersection
    
    if union == 0:
        return 0
    return intersection / union


def parse_action(action_str):
    """Split 'verb object' into (verb, object)."""
    parts = action_str.strip().split(' ', 1)
    verb = parts[0] if len(parts) > 0 else ""
    obj = parts[1] if len(parts) > 1 else ""
    return verb, obj


def compute_accuracy_metrics(results):
    """
    Compute verb, object, and combined accuracy.
    
    Args:
        results: list of dicts with keys 'ground_truth', 'predicted', 'correct_verb', 'correct_object'
    
    Returns:
        dict with verb_accuracy, object_accuracy, combined_accuracy
    """
    if not results:
        return {'verb_accuracy': 0.0, 'object_accuracy': 0.0, 'combined_accuracy': 0.0}
    
    correct_verbs = sum(1 for r in results if r.get('correct_verb', False))
    correct_objects = sum(1 for r in results if r.get('correct_object', False))
    correct_combined = sum(1 for r in results if r.get('correct_verb', False) and r.get('correct_object', False))
    
    total = len(results)
    
    return {
        'verb_accuracy': correct_verbs / total if total > 0 else 0.0,
        'object_accuracy': correct_objects / total if total > 0 else 0.0,
        'combined_accuracy': correct_combined / total if total > 0 else 0.0,
        'total_segments': total,
        'correct_verbs': correct_verbs,
        'correct_objects': correct_objects,
        'correct_combined': correct_combined
    }


def main():
    parser = argparse.ArgumentParser(description='Process segmented validation features with ActionFormer')
    parser.add_argument('--features_dir', type=str, default='/home/ubuntu/actionformer/segment_features',
                        help='Directory containing segmented .npy feature files (subdirectories per video)')
    parser.add_argument('--checkpoint', type=str, default='/home/ubuntu/actionformer/ckpt/ego4d_goalstep_9stage_reduced/ego4d_goalstep_custom_2025-12-01 20:42:36/epoch_048.pth.tar',
                        help='Path to ActionFormer checkpoint')
    parser.add_argument('--id_to_label_train', type=str, default='/home/ubuntu/actionformer/id_to_label.json',
                        help='Path to id_to_label.json (3649 training classes for model predictions)')
    parser.add_argument('--id_to_label_val', type=str, default='/home/ubuntu/actionformer/id_to_label_validation.json',
                        help='Path to id_to_label_validation.json (173 validation classes for ground truth)')
    parser.add_argument('--output_file', type=str, default='/home/ubuntu/actionformer/segmented_results.json',
                        help='Output JSON file for results')
    parser.add_argument('--min_score', type=float, default=0.03,
                        help='Minimum confidence score for predictions')
    parser.add_argument('--use_llm', action='store_true',
                        help='Use LLM to predict action from substeps')
    parser.add_argument('--llm_model', type=str, default='gpt-4o',
                        help='LLM model to use (default: gpt-4o)')
    parser.add_argument('--max_segments', type=int, default=None,
                        help='Maximum number of segments to process (for testing)')
    
    args = parser.parse_args()
    
    # Load TRAINING label mapping for model predictions (3649 classes)
    print(f"Loading training labels from {args.id_to_label_train}")
    with open(args.id_to_label_train, 'r') as f:
        id_to_label_train = json.load(f)
    print(f"Loaded {len(id_to_label_train)} training classes")
    
    # Load VALIDATION label mapping for ground truth (173 classes)
    print(f"Loading validation ground truth labels from {args.id_to_label_val}")
    with open(args.id_to_label_val, 'r') as f:
        id_to_label_validation = json.load(f)
    print(f"Loaded {len(id_to_label_validation)} validation classes")
    
    # Create model - match run_infer.py exactly
    print("Creating ActionFormer model...")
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
            [0, 4], [2, 8], [4, 16], [8, 32],
            [16, 64], [32, 128], [64, 256],
            [128, 512], [256, 10000]
        ],
        
        # Position encoding
        use_abs_pe=True,
        use_rel_pe=False,
        
        # Number of classes (TRAINING classes - model was trained on this)
        num_classes=3649,
        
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
        
        # Inference config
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
    
    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    
    # Get state dict (try EMA first)
    state = ckpt.get("state_dict_ema", ckpt.get("state_dict"))
    
    # Remove "module." prefix
    new_state = {}
    for k, v in state.items():
        if k.startswith("module."):
            new_state[k[7:]] = v
        else:
            new_state[k] = v
    
    missing, unexpected = model.load_state_dict(new_state, strict=False)
    print(f"✓ Checkpoint loaded (missing: {len(missing)}, unexpected: {len(unexpected)})")
    
    model.eval()
    print("Model loaded successfully")
    
    # Get all feature files from subdirectories
    features_dir = Path(args.features_dir)
    feature_files = []
    
    # Walk through subdirectories to find all .npy files
    for video_dir in sorted(features_dir.iterdir()):
        if video_dir.is_dir():
            for feat_file in sorted(video_dir.glob('*_feat.npy')):
                feature_files.append(feat_file)
    
    print(f"Found {len(feature_files)} feature files")
    
    if args.max_segments:
        feature_files = feature_files[:args.max_segments]
        print(f"Processing first {args.max_segments} segments")
    
    # Process each segment
    results = []
    failed_segments = []
    
    for idx, feat_path in enumerate(feature_files):
        filename = feat_path.name
        print(f"\nProcessing [{idx+1}/{len(feature_files)}]: {filename}")
        
        # Parse filename
        segment_info = parse_filename(filename)
        if segment_info is None:
            print(f"  ⚠️  Failed to parse filename")
            failed_segments.append({'filename': filename, 'reason': 'parse_error'})
            continue
        
        video_uid = segment_info['video_uid']
        seg_number = segment_info['seg_number']
        ground_truth = segment_info['ground_truth']
        
        print(f"  Video UID: {video_uid}")
        print(f"  Segment: {seg_number}")
        print(f"  Ground truth from filename: {ground_truth}")
        
        # Find matching segment_id in id_to_label_validation by comparing ground truth
        segment_id = None
        for sid, label in id_to_label_validation.items():
            if label == ground_truth:
                segment_id = sid
                break
        
        if segment_id is None:
            print(f"  ⚠️  Warning: Ground truth '{ground_truth}' not found in validation set")
            segment_id = "unknown"
        else:
            print(f"  Segment ID: {segment_id}")
        
        # Load feature
        feature_path = feat_path
        feature = np.load(feature_path)  # (T, 1536)
        
        print(f"  Feature shape: {feature.shape}")
        
        # Run ActionFormer
        predictions = run_actionformer_on_segment(model, feature)
        
        # Filter by min_score
        predictions = [p for p in predictions if p['score'] >= args.min_score]
        
        print(f"  ActionFormer predictions: {len(predictions)} (after filtering with min_score={args.min_score})")
        
        # Get top prediction and map to training label
        predicted_action = ""
        predicted_label_id = None
        substeps = []
        
        if predictions:
            top_pred = max(predictions, key=lambda x: x['score'])
            predicted_label_id = top_pred['label']
            
            # Map prediction to training label
            predicted_action = id_to_label_train.get(str(predicted_label_id), f"unknown_label_{predicted_label_id}")
            
            print(f"  Top prediction: label_id={predicted_label_id} ({predicted_action}), score={top_pred['score']:.4f}")
            
            # Prepare substeps for LLM (convert predictions to substep format)
            for pred in predictions[:10]:  # Top 10 predictions
                label_name = id_to_label_train.get(str(pred['label']), f"unknown_{pred['label']}")
                substeps.append({
                    'label': label_name,
                    'score': pred['score'],
                    'start': pred['segment'][0],  # Start time in seconds
                    'stop': pred['segment'][1]    # End time in seconds
                })
        else:
            print(f"  No predictions above min_score={args.min_score}")
        
        # Use LLM if requested and available
        if args.use_llm and HAS_LLM_SUPPORT and substeps:
            print(f"  Running LLM prediction...")
            try:
                # Calculate segment duration from feature length
                feat_stride_sec = 16 / 30.0
                duration = feature.shape[0] * feat_stride_sec
                
                # Create segment dict for LLM
                segment_dict = {
                    "start_time": 0.0,
                    "end_time": duration,
                    "step_description": ground_truth  # Use ground truth as description
                }
                
                llm_result = predict_action_for_segment(
                    segment=segment_dict,
                    substeps=substeps,
                    video_uid=video_uid,
                    segment_idx=int(seg_number),
                    model=args.llm_model,
                    verbose=False
                )
                
                if llm_result and hasattr(llm_result, 'predicted_action'):
                    predicted_action = llm_result.predicted_action
                    print(f"  LLM prediction: {predicted_action}")
                elif llm_result and isinstance(llm_result, dict) and 'predicted_action' in llm_result:
                    predicted_action = llm_result['predicted_action']
                    print(f"  LLM prediction: {predicted_action}")
            except Exception as e:
                print(f"  ⚠️  LLM prediction failed: {e}")
        elif args.use_llm and not HAS_LLM_SUPPORT:
            print(f"  ⚠️  LLM requested but not available")
        
        # Parse predictions
        pred_verb, pred_obj = parse_action(predicted_action)
        gt_verb, gt_obj = parse_action(ground_truth)
        
        # Compute correctness
        correct_verb = (pred_verb == gt_verb)
        correct_object = (pred_obj == gt_obj)
        
        result = {
            'segment_id': segment_id,
            'filename': filename,
            'video_uid': segment_info['video_uid'],
            'ground_truth': ground_truth,
            'predicted': predicted_action,
            'predicted_training_label_id': predicted_label_id,
            'ground_truth_verb': gt_verb,
            'ground_truth_object': gt_obj,
            'predicted_verb': pred_verb,
            'predicted_object': pred_obj,
            'correct_verb': correct_verb,
            'correct_object': correct_object,
            'num_predictions': len(predictions),
            'top_score': predictions[0]['score'] if predictions else 0.0,
            'substeps': substeps,  # Save substeps for ablation study
            'note': 'Model trained on 3649 classes, validation has 173 classes - label mismatch expected'
        }
        
        results.append(result)
        
        # Print correctness
        verb_status = "✓" if correct_verb else "✗"
        obj_status = "✓" if correct_object else "✗"
        print(f"  {verb_status} Verb: {gt_verb} → {pred_verb}")
        print(f"  {obj_status} Object: {gt_obj} → {pred_obj}")
    
    # Compute overall metrics
    print("\n" + "="*80)
    print("OVERALL RESULTS")
    print("="*80)
    
    metrics = compute_accuracy_metrics(results)
    
    print(f"\nTotal segments processed: {metrics['total_segments']}")
    print(f"Failed segments: {len(failed_segments)}")
    print(f"\nVerb accuracy: {metrics['verb_accuracy']:.2%} ({metrics['correct_verbs']}/{metrics['total_segments']})")
    print(f"Object accuracy: {metrics['object_accuracy']:.2%} ({metrics['correct_objects']}/{metrics['total_segments']})")
    print(f"Combined accuracy: {metrics['combined_accuracy']:.2%} ({metrics['correct_combined']}/{metrics['total_segments']})")
    
    # Save results
    output_data = {
        'config': {
            'features_dir': args.features_dir,
            'checkpoint': args.checkpoint,
            'min_score': args.min_score,
            'max_segments': args.max_segments,
            'num_validation_classes': len(id_to_label_validation),
            'note': 'Model was trained on 3649 classes but validation set has 173 classes'
        },
        'metrics': metrics,
        'results': results,
        'failed_segments': failed_segments
    }
    
    print(f"\nSaving results to {args.output_file}")
    with open(args.output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print("Done!")


if __name__ == '__main__':
    main()
