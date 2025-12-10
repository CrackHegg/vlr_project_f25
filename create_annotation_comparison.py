"""
Create side-by-side comparison of ground truth and predicted high-level actions.
Generates a JSON file suitable for video annotation visualization.
"""

import json
import argparse
from pathlib import Path


def load_ground_truth(video_uid, gt_file):
    """Load ground truth high-level steps for a video."""
    with open(gt_file, 'r') as f:
        data = json.load(f)
    
    # Find the video in the dataset
    for video in data.get('videos', []):
        if video.get('video_uid') == video_uid:
            segments = video.get('segments', [])
            
            # Extract high-level steps (top-level segments with step_description)
            steps = []
            for seg in segments:
                step_desc = seg.get('step_description', '')
                start_time = seg.get('start_time', 0)
                end_time = seg.get('end_time', 0)
                
                if step_desc:
                    steps.append({
                        'action': step_desc,
                        'start': start_time,
                        'stop': end_time
                    })
            
            return steps, video.get('goal_description', 'Unknown goal')
    
    return [], 'Video not found'


def load_predictions(prediction_file):
    """Load predicted high-level steps."""
    with open(prediction_file, 'r') as f:
        data = json.load(f)
    
    # Check if it's the full pipeline output format
    if 'stage4' in data:
        data = data['stage4']
    
    # Extract final_actions if present
    if 'final_actions' in data:
        data = data['final_actions']
    
    # Extract high-level actions (no substeps)
    steps = []
    for item in data:
        if isinstance(item, dict):
            steps.append({
                'action': item.get('action', ''),
                'start': item.get('start', 0),
                'stop': item.get('stop', 0),
                'verb': item.get('verb', '')
            })
    
    return steps


def create_comparison_annotation(video_uid, gt_file, pred_file, output_file):
    """Create side-by-side comparison JSON."""
    
    # Load data
    gt_steps, goal = load_ground_truth(video_uid, gt_file)
    pred_steps = load_predictions(pred_file)
    
    print(f"Video: {video_uid}")
    print(f"Goal: {goal}")
    print(f"Ground truth steps: {len(gt_steps)}")
    print(f"Predicted steps: {len(pred_steps)}")
    
    # Calculate video duration
    video_duration = 0
    if gt_steps:
        video_duration = max(s['stop'] for s in gt_steps)
    if pred_steps:
        video_duration = max(video_duration, max(s['stop'] for s in pred_steps))
    
    # Create comparison structure
    comparison = {
        'video_uid': video_uid,
        'goal_description': goal,
        'video_duration': video_duration,
        'ground_truth': {
            'num_steps': len(gt_steps),
            'steps': gt_steps
        },
        'predicted': {
            'num_steps': len(pred_steps),
            'steps': pred_steps
        }
    }
    
    # Save comparison
    with open(output_file, 'w') as f:
        json.dump(comparison, f, indent=2)
    
    print(f"\n✓ Saved comparison to: {output_file}")
    
    # Print summary
    print("\nGround Truth Steps:")
    for i, step in enumerate(gt_steps, 1):
        print(f"  {i}. [{step['start']:.1f}s - {step['stop']:.1f}s] {step['action']}")
    
    print("\nPredicted Steps:")
    for i, step in enumerate(pred_steps, 1):
        print(f"  {i}. [{step['start']:.1f}s - {step['stop']:.1f}s] {step['action']}")
    
    return comparison


def create_html_visualization(comparison, output_html):
    """Create an HTML visualization of the comparison."""
    
    video_uid = comparison['video_uid']
    goal = comparison['goal_description']
    duration = comparison['video_duration']
    gt_steps = comparison['ground_truth']['steps']
    pred_steps = comparison['predicted']['steps']
    
    html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Action Comparison - {video_uid}</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }}
        .header {{
            background-color: #2c3e50;
            color: white;
            padding: 20px;
            border-radius: 5px;
            margin-bottom: 20px;
        }}
        .container {{
            display: flex;
            gap: 20px;
            margin-bottom: 20px;
        }}
        .column {{
            flex: 1;
            background-color: white;
            padding: 20px;
            border-radius: 5px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .column h2 {{
            margin-top: 0;
            padding-bottom: 10px;
            border-bottom: 3px solid #3498db;
        }}
        .ground-truth h2 {{
            border-bottom-color: #27ae60;
        }}
        .predicted h2 {{
            border-bottom-color: #e74c3c;
        }}
        .step {{
            margin: 15px 0;
            padding: 15px;
            background-color: #ecf0f1;
            border-radius: 5px;
            border-left: 4px solid #3498db;
        }}
        .ground-truth .step {{
            border-left-color: #27ae60;
        }}
        .predicted .step {{
            border-left-color: #e74c3c;
        }}
        .step-header {{
            font-weight: bold;
            margin-bottom: 5px;
            color: #2c3e50;
        }}
        .timestamp {{
            color: #7f8c8d;
            font-size: 0.9em;
        }}
        .stats {{
            background-color: #ecf0f1;
            padding: 15px;
            border-radius: 5px;
            margin-bottom: 20px;
        }}
        .stat-item {{
            display: inline-block;
            margin-right: 30px;
        }}
        .stat-label {{
            font-weight: bold;
            color: #2c3e50;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>Action Comparison</h1>
        <p><strong>Video ID:</strong> {video_uid}</p>
        <p><strong>Goal:</strong> {goal}</p>
        <p><strong>Duration:</strong> {duration:.1f} seconds ({duration/60:.1f} minutes)</p>
    </div>
    
    <div class="stats">
        <div class="stat-item">
            <span class="stat-label">Ground Truth Steps:</span> {len(gt_steps)}
        </div>
        <div class="stat-item">
            <span class="stat-label">Predicted Steps:</span> {len(pred_steps)}
        </div>
    </div>
    
    <div class="container">
        <div class="column ground-truth">
            <h2>Ground Truth</h2>
"""
    
    # Add ground truth steps
    for i, step in enumerate(gt_steps, 1):
        html_content += f"""
            <div class="step">
                <div class="step-header">{i}. {step['action']}</div>
                <div class="timestamp">{step['start']:.1f}s - {step['stop']:.1f}s ({step['stop']-step['start']:.1f}s duration)</div>
            </div>
"""
    
    html_content += """
        </div>
        
        <div class="column predicted">
            <h2>Predicted</h2>
"""
    
    # Add predicted steps
    for i, step in enumerate(pred_steps, 1):
        verb = step.get('verb', '')
        verb_info = f" <span style='color: #7f8c8d;'>[{verb}]</span>" if verb else ""
        html_content += f"""
            <div class="step">
                <div class="step-header">{i}. {step['action']}{verb_info}</div>
                <div class="timestamp">{step['start']:.1f}s - {step['stop']:.1f}s ({step['stop']-step['start']:.1f}s duration)</div>
            </div>
"""
    
    html_content += """
        </div>
    </div>
</body>
</html>
"""
    
    with open(output_html, 'w') as f:
        f.write(html_content)
    
    print(f"✓ Saved HTML visualization to: {output_html}")


def main():
    parser = argparse.ArgumentParser(
        description='Create side-by-side comparison of ground truth and predicted actions'
    )
    parser.add_argument(
        '--video_uid',
        type=str,
        required=True,
        help='Video UID to compare'
    )
    parser.add_argument(
        '--gt_file',
        type=str,
        default='/home/ubuntu/actionformer/goalstep_val_cooking_reduced_descriptions.json',
        help='Path to ground truth JSON file'
    )
    parser.add_argument(
        '--pred_file',
        type=str,
        default=None,
        help='Path to prediction JSON file (default: pipeline_outputs/{video_uid}/final/{video_uid}_hierarchical_actions.json)'
    )
    parser.add_argument(
        '--output_json',
        type=str,
        default=None,
        help='Output JSON file (default: pipeline_outputs/{video_uid}/final/{video_uid}_comparison.json)'
    )
    parser.add_argument(
        '--output_html',
        type=str,
        default=None,
        help='Output HTML file (default: pipeline_outputs/{video_uid}/final/{video_uid}_comparison.html)'
    )
    
    args = parser.parse_args()
    
    video_uid = args.video_uid
    
    # Set default paths
    if args.pred_file is None:
        args.pred_file = f'/home/ubuntu/actionformer/pipeline_outputs/{video_uid}/final/{video_uid}_hierarchical_actions.json'
    
    if args.output_json is None:
        args.output_json = f'/home/ubuntu/actionformer/pipeline_outputs/{video_uid}/final/{video_uid}_comparison.json'
    
    if args.output_html is None:
        args.output_html = f'/home/ubuntu/actionformer/pipeline_outputs/{video_uid}/final/{video_uid}_comparison.html'
    
    # Check if files exist
    if not Path(args.gt_file).exists():
        print(f"Error: Ground truth file not found: {args.gt_file}")
        return
    
    if not Path(args.pred_file).exists():
        print(f"Error: Prediction file not found: {args.pred_file}")
        return
    
    # Create comparison
    comparison = create_comparison_annotation(
        video_uid,
        args.gt_file,
        args.pred_file,
        args.output_json
    )
    
    # Create HTML visualization
    create_html_visualization(comparison, args.output_html)


if __name__ == '__main__':
    main()
