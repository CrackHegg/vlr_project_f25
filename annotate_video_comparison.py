"""
Annotate full-scale video with ground truth (green) and predicted (red) action overlays.
Outputs the annotated video to the pipeline outputs directory.
"""

import cv2
import json
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm


def load_comparison_data(comparison_file):
    """Load the comparison JSON with GT and predictions."""
    with open(comparison_file, 'r') as f:
        return json.load(f)


def draw_action_bars(frame, current_time, gt_steps, pred_steps, video_duration):
    """Draw action timeline bars on the frame."""
    height, width = frame.shape[:2]
    
    # Define bar properties
    timeline_height = 30
    bar_margin = 10
    
    # Create semi-transparent overlay
    overlay = frame.copy()
    
    # Draw timeline bar at bottom
    timeline_y = height - timeline_height - bar_margin
    cv2.rectangle(overlay, (10, timeline_y), (width - 10, timeline_y + timeline_height),
                  (0, 0, 0), -1)
    
    # Blend with original frame
    alpha = 0.6
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
    
    # Calculate timeline dimensions
    timeline_width = width - 20
    pixels_per_second = timeline_width / video_duration if video_duration > 0 else 0
    
    # Draw GT actions (green) on timeline
    active_gt = None
    for step in gt_steps:
        start_x = int(10 + step['start'] * pixels_per_second)
        end_x = int(10 + step['stop'] * pixels_per_second)
        
        # Draw on timeline
        cv2.rectangle(frame, (start_x, timeline_y + 5), (end_x, timeline_y + 15),
                     (0, 255, 0), -1)
        
        # Check if current step is active
        if step['start'] <= current_time <= step['stop']:
            active_gt = step['action']
    
    # Draw predicted actions (red) on timeline
    active_pred = None
    for step in pred_steps:
        start_x = int(10 + step['start'] * pixels_per_second)
        end_x = int(10 + step['stop'] * pixels_per_second)
        
        # Draw on timeline
        cv2.rectangle(frame, (start_x, timeline_y + 15), (end_x, timeline_y + 25),
                     (0, 0, 255), -1)
        
        # Check if current step is active
        if step['start'] <= current_time <= step['stop']:
            active_pred = step['action']
    
    # Draw current time indicator on timeline
    current_x = int(10 + current_time * pixels_per_second)
    cv2.line(frame, (current_x, timeline_y), (current_x, timeline_y + timeline_height),
             (255, 255, 255), 2)
    
    # Add current time text
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    
    time_text = f"{current_time:.1f}s / {video_duration:.1f}s"
    text_size = cv2.getTextSize(time_text, font, font_scale, thickness)[0]
    cv2.putText(frame, time_text, (width - text_size[0] - 15, timeline_y + 20),
                font, font_scale, (255, 255, 255), thickness)
    
    return frame, active_gt, active_pred


def draw_current_actions(frame, active_gt, active_pred, goal):
    """Draw the current active actions as text overlays."""
    height, width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Draw goal at top
    goal_text = f"Goal: {goal}"
    if len(goal_text) > 100:
        goal_text = goal_text[:97] + "..."
    
    # Create background for goal
    goal_y = height - 180
    cv2.rectangle(frame, (10, goal_y), (width - 10, goal_y + 30),
                 (50, 50, 50), -1)
    cv2.putText(frame, goal_text, (15, goal_y + 20), font, 0.5,
                (255, 255, 255), 1)
    
    # Draw current GT action
    gt_y = height - 140
    gt_text = f"Ground Truth: {active_gt if active_gt else 'None'}"
    if len(gt_text) > 100:
        gt_text = gt_text[:97] + "..."
    
    cv2.rectangle(frame, (10, gt_y), (width - 10, gt_y + 30),
                 (0, 100, 0), -1)
    cv2.putText(frame, gt_text, (15, gt_y + 20), font, 0.6,
                (255, 255, 255), 2)
    
    # Draw current predicted action
    pred_y = height - 100
    pred_text = f"Predicted: {active_pred if active_pred else 'None'}"
    if len(pred_text) > 100:
        pred_text = pred_text[:97] + "..."
    
    cv2.rectangle(frame, (10, pred_y), (width - 10, pred_y + 30),
                 (0, 0, 100), -1)
    cv2.putText(frame, pred_text, (15, pred_y + 20), font, 0.6,
                (255, 255, 255), 2)
    
    return frame


def annotate_video(video_path, comparison_data, output_path):
    """Annotate the video with GT and predicted actions."""
    
    # Extract data
    video_uid = comparison_data['video_uid']
    goal = comparison_data['goal_description']
    video_duration = comparison_data['video_duration']
    gt_steps = comparison_data['ground_truth']['steps']
    pred_steps = comparison_data['predicted']['steps']
    
    print(f"\nAnnotating video: {video_uid}")
    print(f"Video path: {video_path}")
    print(f"Output path: {output_path}")
    print(f"Duration: {video_duration:.1f}s")
    print(f"GT steps: {len(gt_steps)}")
    print(f"Predicted steps: {len(pred_steps)}")
    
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
    
    print(f"Video properties: {width}x{height} @ {fps:.2f} FPS, {total_frames} frames")
    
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
    
    # Process frames
    frame_count = 0
    with tqdm(total=total_frames, desc="Annotating frames") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Calculate current time
            current_time = frame_count / fps
            
            # Draw action bars and timeline
            frame, active_gt, active_pred = draw_action_bars(
                frame, current_time, gt_steps, pred_steps, video_duration
            )
            
            # Draw current action text
            frame = draw_current_actions(frame, active_gt, active_pred, goal)
            
            # Write frame
            out.write(frame)
            
            frame_count += 1
            pbar.update(1)
    
    # Release resources
    cap.release()
    out.release()
    
    print(f"\n✓ Annotated video saved to: {output_path}")
    print(f"  Total frames processed: {frame_count}")


def main():
    parser = argparse.ArgumentParser(
        description='Annotate video with ground truth and predicted actions'
    )
    parser.add_argument(
        '--video_uid',
        type=str,
        required=True,
        help='Video UID to annotate'
    )
    parser.add_argument(
        '--video_dir',
        type=str,
        default='/home/ubuntu/actionformer/goalstep_videos/v2/full_scale',
        help='Directory containing full-scale videos'
    )
    parser.add_argument(
        '--comparison_file',
        type=str,
        default=None,
        help='Path to comparison JSON file (default: pipeline_outputs/{video_uid}/final/{video_uid}_comparison.json)'
    )
    parser.add_argument(
        '--output_video',
        type=str,
        default=None,
        help='Output video path (default: pipeline_outputs/{video_uid}/final/{video_uid}_annotated.mp4)'
    )
    
    args = parser.parse_args()
    
    video_uid = args.video_uid
    
    # Set default paths
    if args.comparison_file is None:
        args.comparison_file = f'/home/ubuntu/actionformer/pipeline_outputs/{video_uid}/final/{video_uid}_comparison.json'
    
    if args.output_video is None:
        args.output_video = f'/home/ubuntu/actionformer/pipeline_outputs/{video_uid}/final/{video_uid}_annotated.mp4'
    
    # Find video file
    video_path = Path(args.video_dir) / f"{video_uid}.mp4"
    
    if not video_path.exists():
        print(f"Error: Video file not found: {video_path}")
        return
    
    if not Path(args.comparison_file).exists():
        print(f"Error: Comparison file not found: {args.comparison_file}")
        print(f"Please run create_annotation_comparison.py first to generate the comparison file.")
        return
    
    # Load comparison data
    comparison_data = load_comparison_data(args.comparison_file)
    
    # Annotate video
    annotate_video(video_path, comparison_data, args.output_video)


if __name__ == '__main__':
    main()
