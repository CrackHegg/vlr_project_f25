"""
Evaluate validation set predictions and compute accuracy metrics.
Runs the full pipeline on all validation videos and computes:
- Verb accuracy
- Object accuracy
- Combined (exact match) accuracy
"""

import json
import sys
import subprocess
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict


def parse_action(action: str) -> Tuple[str, str]:
    """Parse action string into verb and object."""
    parts = action.strip().split()
    if len(parts) >= 2:
        verb = parts[0]
        obj = parts[1]
    elif len(parts) == 1:
        verb = parts[0]
        obj = ""
    else:
        verb = ""
        obj = ""
    return verb, obj


def compute_accuracy_metrics(predictions_dir: Path, validation_file: str, verbose: bool = True) -> Dict:
    """
    Compute accuracy metrics from all prediction files.
    
    Args:
        predictions_dir: Directory containing prediction JSON files
        validation_file: Path to validation JSON with ground truth
        verbose: Print detailed results
    
    Returns:
        Dict with accuracy metrics
    """
    # Load validation data
    with open(validation_file, 'r') as f:
        validation_data = json.load(f)
    
    # Create lookup for video UIDs
    video_uids = [video["video_uid"] for video in validation_data.get("videos", [])]
    
    # Collect all predictions
    total_segments = 0
    verb_correct = 0
    object_correct = 0
    combined_correct = 0
    
    per_video_results = []
    errors = []
    
    for video_uid in video_uids:
        pred_file = predictions_dir / video_uid / "final" / f"{video_uid}_predictions.json"
        
        if not pred_file.exists():
            if verbose:
                print(f"⚠ Missing predictions for {video_uid}")
            errors.append(f"Missing predictions: {video_uid}")
            continue
        
        # Load predictions
        try:
            with open(pred_file, 'r') as f:
                pred_data = json.load(f)
        except Exception as e:
            errors.append(f"Error loading {video_uid}: {e}")
            continue
        
        predictions = pred_data.get("predictions", [])
        video_total = len(predictions)
        video_verb_correct = 0
        video_object_correct = 0
        video_combined_correct = 0
        
        for pred in predictions:
            gt = pred["ground_truth"]
            prediction = pred["prediction"]
            
            # Parse ground truth
            gt_action = gt["description"]
            gt_verb, gt_object = parse_action(gt_action)
            
            # Parse prediction
            pred_action = prediction["action"]
            pred_verb = prediction["verb"]
            pred_object = prediction["object"]
            
            # Compute matches
            verb_match = (pred_verb.lower() == gt_verb.lower())
            object_match = (pred_object.lower() == gt_object.lower())
            combined_match = verb_match and object_match
            
            if verb_match:
                video_verb_correct += 1
                verb_correct += 1
            if object_match:
                video_object_correct += 1
                object_correct += 1
            if combined_match:
                video_combined_correct += 1
                combined_correct += 1
            
            total_segments += 1
        
        # Store per-video results
        video_result = {
            "video_uid": video_uid,
            "total": video_total,
            "verb_correct": video_verb_correct,
            "object_correct": video_object_correct,
            "combined_correct": video_combined_correct,
            "verb_accuracy": video_verb_correct / video_total if video_total > 0 else 0,
            "object_accuracy": video_object_correct / video_total if video_total > 0 else 0,
            "combined_accuracy": video_combined_correct / video_total if video_total > 0 else 0
        }
        per_video_results.append(video_result)
        
        if verbose:
            print(f"✓ {video_uid}: {video_total} segments - "
                  f"V:{video_verb_correct}/{video_total} ({video_result['verb_accuracy']*100:.1f}%), "
                  f"O:{video_object_correct}/{video_total} ({video_result['object_accuracy']*100:.1f}%), "
                  f"C:{video_combined_correct}/{video_total} ({video_result['combined_accuracy']*100:.1f}%)")
    
    # Compute overall metrics
    verb_accuracy = verb_correct / total_segments if total_segments > 0 else 0
    object_accuracy = object_correct / total_segments if total_segments > 0 else 0
    combined_accuracy = combined_correct / total_segments if total_segments > 0 else 0
    
    results = {
        "total_videos": len(video_uids),
        "videos_evaluated": len(per_video_results),
        "total_segments": total_segments,
        "verb_correct": verb_correct,
        "object_correct": object_correct,
        "combined_correct": combined_correct,
        "verb_accuracy": verb_accuracy,
        "object_accuracy": object_accuracy,
        "combined_accuracy": combined_accuracy,
        "per_video_results": per_video_results,
        "errors": errors
    }
    
    return results


def run_pipeline_on_video(
    video_uid: str,
    omnivore_features_dir: str,
    output_dir: str,
    model_ckpt: str,
    config: str,
    id_to_label: str,
    validation_file: str,
    llm_model: str,
    min_score: float,
    verbose: bool = True
) -> bool:
    """Run the full pipeline on a single video."""
    
    cmd = [
        "python", "full_pipeline_ego4d.py",
        "--video_uid", video_uid,
        "--omnivore_features_dir", omnivore_features_dir,
        "--output_dir", output_dir,
        "--model_ckpt", model_ckpt,
        "--config", config,
        "--id_to_label", id_to_label,
        "--validation_file", validation_file,
        "--llm_model", llm_model,
        "--min_score", str(min_score),
        "--skip_feature_check"
    ]
    
    if verbose:
        print(f"\nProcessing {video_uid}...")
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=not verbose,
            text=True,
            check=False
        )
        
        if result.returncode != 0:
            if verbose:
                print(f"✗ Pipeline failed for {video_uid}")
                if not verbose and result.stderr:
                    print(f"  Error: {result.stderr[:200]}")
            return False
        
        if verbose:
            print(f"✓ Completed {video_uid}")
        return True
        
    except Exception as e:
        if verbose:
            print(f"✗ Exception for {video_uid}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate validation set predictions'
    )
    parser.add_argument(
        '--validation_file',
        type=str,
        default='/home/ubuntu/actionformer/goalstep_val_cooking_reduced_descriptions.json',
        help='Path to validation JSON file'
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
        '--llm_model',
        type=str,
        default='gpt-4o',
        help='OpenAI model to use for predictions'
    )
    parser.add_argument(
        '--min_score',
        type=float,
        default=0.1,
        help='Minimum confidence score for detections'
    )
    parser.add_argument(
        '--skip_pipeline',
        action='store_true',
        help='Skip running pipeline, only compute metrics from existing predictions'
    )
    parser.add_argument(
        '--output_results',
        type=str,
        default='validation_evaluation_results.json',
        help='Output file for evaluation results'
    )
    parser.add_argument(
        '--max_videos',
        type=int,
        default=None,
        help='Maximum number of videos to process (for testing)'
    )
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Suppress per-video output'
    )
    
    args = parser.parse_args()
    
    # Load validation data to get video UIDs
    print(f"Loading validation data from {args.validation_file}...")
    with open(args.validation_file, 'r') as f:
        validation_data = json.load(f)
    
    videos = validation_data.get("videos", [])
    video_uids = [video["video_uid"] for video in videos]
    
    if args.max_videos:
        video_uids = video_uids[:args.max_videos]
    
    print(f"✓ Found {len(video_uids)} videos in validation set")
    
    # Run pipeline on all videos (if not skipped)
    if not args.skip_pipeline:
        print("\n" + "="*80)
        print("RUNNING PIPELINE ON ALL VALIDATION VIDEOS")
        print("="*80)
        
        success_count = 0
        failed_videos = []
        
        for i, video_uid in enumerate(video_uids, 1):
            print(f"\n[{i}/{len(video_uids)}] {video_uid}")
            print("-"*80)
            
            success = run_pipeline_on_video(
                video_uid=video_uid,
                omnivore_features_dir=args.omnivore_features_dir,
                output_dir=args.output_dir,
                model_ckpt=args.model_ckpt,
                config=args.config,
                id_to_label=args.id_to_label,
                validation_file=args.validation_file,
                llm_model=args.llm_model,
                min_score=args.min_score,
                verbose=not args.quiet
            )
            
            if success:
                success_count += 1
            else:
                failed_videos.append(video_uid)
        
        print("\n" + "="*80)
        print(f"Pipeline completed: {success_count}/{len(video_uids)} videos successful")
        if failed_videos:
            print(f"Failed videos: {', '.join(failed_videos)}")
        print("="*80)
    
    # Compute accuracy metrics
    print("\n" + "="*80)
    print("COMPUTING ACCURACY METRICS")
    print("="*80)
    
    predictions_dir = Path(args.output_dir)
    results = compute_accuracy_metrics(
        predictions_dir=predictions_dir,
        validation_file=args.validation_file,
        verbose=not args.quiet
    )
    
    # Print summary
    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    print(f"Total videos: {results['total_videos']}")
    print(f"Videos evaluated: {results['videos_evaluated']}")
    print(f"Total segments: {results['total_segments']}")
    print()
    print(f"Verb Accuracy:     {results['verb_correct']:4d}/{results['total_segments']:4d} = {results['verb_accuracy']*100:6.2f}%")
    print(f"Object Accuracy:   {results['object_correct']:4d}/{results['total_segments']:4d} = {results['object_accuracy']*100:6.2f}%")
    print(f"Combined Accuracy: {results['combined_correct']:4d}/{results['total_segments']:4d} = {results['combined_accuracy']*100:6.2f}%")
    
    if results['errors']:
        print(f"\nErrors encountered: {len(results['errors'])}")
        for error in results['errors'][:5]:
            print(f"  - {error}")
        if len(results['errors']) > 5:
            print(f"  ... and {len(results['errors']) - 5} more")
    
    print("="*80)
    
    # Save results
    with open(args.output_results, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Results saved to {args.output_results}")
    
    # Exit with success/failure based on whether we got any results
    sys.exit(0 if results['videos_evaluated'] > 0 else 1)


if __name__ == '__main__':
    main()
