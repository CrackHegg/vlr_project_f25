"""
Annotate a single video segment with ground truth and predicted action.
For visualizing individual segment predictions.
"""

import cv2
import json
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm


def annotate_segment(video_path, ground_truth, predicted, output_path):
    """Annotate a single segment video with GT and prediction overlays."""
    
    print(f"\nAnnotating segment video")
    print(f"Video path: {video_path}")
    print(f"Ground truth: {ground_truth}")
    print(f"Predicted: {predicted}")
    print(f"Output path: {output_path}")
    
    # Open video
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        return
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    
    print(f"Video properties: {width}x{height} @ {fps:.2f} FPS, {total_frames} frames, {duration:.1f}s")
    
    # Create output directory
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    if not out.isOpened():
        print(f"Error: Could not create output video file: {output_path}")
        cap.release()
        return
    
    # Check if prediction is correct
    is_correct = (ground_truth == predicted)
    
    # Process frames
    frame_count = 0
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    with tqdm(total=total_frames, desc="Annotating frames") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Calculate current time
            current_time = frame_count / fps
            
            # Create semi-transparent overlay for text boxes
            overlay = frame.copy()
            
            # Draw background boxes for text
            text_y_start = 50
            box_height = 40
            
            # Ground truth box (green)
            cv2.rectangle(overlay, (10, text_y_start), (width - 10, text_y_start + box_height),
                         (0, 150, 0), -1)
            
            # Prediction box (green if correct, red if incorrect)
            pred_y = text_y_start + box_height + 10
            box_color = (0, 150, 0) if is_correct else (0, 0, 150)
            cv2.rectangle(overlay, (10, pred_y), (width - 10, pred_y + box_height),
                         box_color, -1)
            
            # Status box at bottom
            status_y = height - 50
            status_color = (0, 150, 0) if is_correct else (0, 0, 150)
            cv2.rectangle(overlay, (10, status_y), (width - 10, status_y + 40),
                         status_color, -1)
            
            # Blend overlay with frame
            alpha = 0.7
            frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
            
            # Add text labels
            gt_text = f"Ground Truth: {ground_truth}"
            pred_text = f"Predicted: {predicted}"
            status_text = "✓ CORRECT" if is_correct else "✗ INCORRECT"
            time_text = f"Time: {current_time:.1f}s / {duration:.1f}s"
            
            # Draw text (white)
            cv2.putText(frame, gt_text, (20, text_y_start + 28), font, 0.7,
                       (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, pred_text, (20, pred_y + 28), font, 0.7,
                       (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, status_text, (20, status_y + 28), font, 0.9,
                       (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, time_text, (width - 200, status_y + 28), font, 0.6,
                       (255, 255, 255), 2, cv2.LINE_AA)
            
            # Write frame
            out.write(frame)
            
            frame_count += 1
            pbar.update(1)
    
    # Release resources
    cap.release()
    out.release()
    
    print(f"\n✓ Annotated video saved to: {output_path}")
    print(f"  Total frames processed: {frame_count}")
    print(f"  Result: {'CORRECT' if is_correct else 'INCORRECT'}")


def main():
    parser = argparse.ArgumentParser(
        description='Annotate a single video segment with GT and prediction'
    )
    parser.add_argument(
        '--video_uid',
        type=str,
        required=True,
        help='Video UID'
    )
    parser.add_argument(
        '--segment_idx',
        type=int,
        required=True,
        help='Segment index (e.g., 0, 1, 2...)'
    )
    parser.add_argument(
        '--ground_truth',
        type=str,
        required=True,
        help='Ground truth action (e.g., "set_up utensils")'
    )
    parser.add_argument(
        '--predicted',
        type=str,
        required=True,
        help='Predicted action (e.g., "set_up utensils")'
    )
    parser.add_argument(
        '--segments_dir',
        type=str,
        default='/home/ubuntu/actionformer/extracted_segments',
        help='Directory containing segmented videos'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='/home/ubuntu/actionformer/annotated_segments',
        help='Output directory for annotated videos'
    )
    
    args = parser.parse_args()
    
    # Find the video file
    video_dir = Path(args.segments_dir) / args.video_uid
    
    # Try to find the segment file (it includes the ground truth in the filename)
    pattern = f"{args.video_uid}_seg{args.segment_idx}_*.mp4"
    matching_files = list(video_dir.glob(pattern))
    
    if not matching_files:
        print(f"Error: No video file found matching pattern: {video_dir / pattern}")
        return
    
    if len(matching_files) > 1:
        print(f"Warning: Multiple files found, using first one: {matching_files[0]}")
    
    video_path = matching_files[0]
    
    # Create output path
    output_filename = f"{args.video_uid}_seg{args.segment_idx}_annotated.mp4"
    output_path = Path(args.output_dir) / output_filename
    
    # Annotate video
    annotate_segment(video_path, args.ground_truth, args.predicted, output_path)


if __name__ == '__main__':
    main()
