"""
Analyze training videos to determine the average number of high-level steps per minute.
This helps calibrate the LLM pipeline to predict an appropriate number of steps.
"""

import json
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict


def analyze_training_data(train_file):
    """
    Analyze training data to compute steps per minute statistics.
    
    Args:
        train_file: Path to goalstep training JSON file
        
    Returns:
        Dictionary with statistics
    """
    with open(train_file, 'r') as f:
        data = json.load(f)
    
    videos = data.get('videos', [])
    
    print(f"Analyzing {len(videos)} training videos...")
    print("="*80)
    
    # Collect statistics
    steps_per_minute_list = []
    video_stats = []
    
    for video in videos:
        video_uid = video.get('video_uid', 'unknown')
        segments = video.get('segments', [])
        
        if not segments:
            continue
        
        # Calculate video duration from segments
        start_times = [seg.get('start_time', 0) for seg in segments]
        end_times = [seg.get('end_time', 0) for seg in segments]
        
        video_start = min(start_times) if start_times else 0
        video_end = max(end_times) if end_times else 0
        video_duration_sec = video_end - video_start
        video_duration_min = video_duration_sec / 60.0
        
        # Count unique high-level steps
        num_steps = len(segments)
        
        # Calculate steps per minute
        if video_duration_min > 0:
            steps_per_minute = num_steps / video_duration_min
        else:
            steps_per_minute = 0
        
        steps_per_minute_list.append(steps_per_minute)
        
        video_stats.append({
            'video_uid': video_uid,
            'duration_sec': video_duration_sec,
            'duration_min': video_duration_min,
            'num_steps': num_steps,
            'steps_per_minute': steps_per_minute
        })
    
    # Compute aggregate statistics
    steps_per_minute_array = np.array(steps_per_minute_list)
    
    stats = {
        'num_videos': len(videos),
        'num_analyzed': len(steps_per_minute_list),
        'mean_steps_per_minute': float(np.mean(steps_per_minute_array)),
        'median_steps_per_minute': float(np.median(steps_per_minute_array)),
        'std_steps_per_minute': float(np.std(steps_per_minute_array)),
        'min_steps_per_minute': float(np.min(steps_per_minute_array)),
        'max_steps_per_minute': float(np.max(steps_per_minute_array)),
        'percentile_25': float(np.percentile(steps_per_minute_array, 25)),
        'percentile_75': float(np.percentile(steps_per_minute_array, 75)),
        'percentile_90': float(np.percentile(steps_per_minute_array, 90)),
        'video_stats': video_stats
    }
    
    return stats


def print_statistics(stats):
    """Print formatted statistics."""
    print("\n" + "="*80)
    print("STEPS PER MINUTE ANALYSIS")
    print("="*80)
    
    print(f"\nDataset Overview:")
    print(f"  Total videos: {stats['num_videos']}")
    print(f"  Analyzed videos: {stats['num_analyzed']}")
    
    print(f"\nSteps Per Minute Statistics:")
    print(f"  Mean:       {stats['mean_steps_per_minute']:.3f} steps/minute")
    print(f"  Median:     {stats['median_steps_per_minute']:.3f} steps/minute")
    print(f"  Std Dev:    {stats['std_steps_per_minute']:.3f}")
    print(f"  Min:        {stats['min_steps_per_minute']:.3f} steps/minute")
    print(f"  Max:        {stats['max_steps_per_minute']:.3f} steps/minute")
    
    print(f"\nPercentiles:")
    print(f"  25th:       {stats['percentile_25']:.3f} steps/minute")
    print(f"  75th:       {stats['percentile_75']:.3f} steps/minute")
    print(f"  90th:       {stats['percentile_90']:.3f} steps/minute")
    
    print(f"\nRecommendations for LLM Pipeline:")
    mean_spm = stats['mean_steps_per_minute']
    median_spm = stats['median_steps_per_minute']
    
    print(f"  For a video of duration D minutes:")
    print(f"    Conservative estimate: {median_spm:.2f} * D steps")
    print(f"    Average estimate:      {mean_spm:.2f} * D steps")
    print(f"    Upper bound (75th):    {stats['percentile_75']:.2f} * D steps")
    
    print(f"\n  Example for 5-minute video:")
    print(f"    Conservative: {int(median_spm * 5)} steps")
    print(f"    Average:      {int(mean_spm * 5)} steps")
    print(f"    Upper bound:  {int(stats['percentile_75'] * 5)} steps")
    
    print(f"\n  Example for 10-minute video:")
    print(f"    Conservative: {int(median_spm * 10)} steps")
    print(f"    Average:      {int(mean_spm * 10)} steps")
    print(f"    Upper bound:  {int(stats['percentile_75'] * 10)} steps")
    
    # Suggest formula for pipeline
    print(f"\n  Suggested formula for prompt_pipeline.py:")
    print(f"    suggested_steps = min(20, max(3, int(video_duration_minutes * {mean_spm:.2f})))")
    print(f"    - This uses the mean steps/minute")
    print(f"    - Caps at 20 (max steps limit)")
    print(f"    - Floor of 3 steps minimum")


def print_video_details(stats, sort_by='steps_per_minute', limit=10):
    """Print detailed statistics for individual videos."""
    video_stats = stats['video_stats']
    
    # Sort videos
    if sort_by == 'steps_per_minute':
        sorted_videos = sorted(video_stats, key=lambda x: x['steps_per_minute'], reverse=True)
        print(f"\n\nTop {limit} videos by steps per minute:")
    elif sort_by == 'duration':
        sorted_videos = sorted(video_stats, key=lambda x: x['duration_min'], reverse=True)
        print(f"\n\nTop {limit} longest videos:")
    elif sort_by == 'num_steps':
        sorted_videos = sorted(video_stats, key=lambda x: x['num_steps'], reverse=True)
        print(f"\n\nTop {limit} videos by number of steps:")
    else:
        sorted_videos = video_stats
        print(f"\n\nFirst {limit} videos:")
    
    print("-"*80)
    print(f"{'Video UID':<40} {'Duration':<12} {'Steps':<8} {'Steps/Min':<10}")
    print("-"*80)
    
    for video in sorted_videos[:limit]:
        duration_str = f"{video['duration_min']:.2f} min"
        print(f"{video['video_uid']:<40} {duration_str:<12} {video['num_steps']:<8} {video['steps_per_minute']:.3f}")
    
    print("-"*80)


def create_distribution_bins(stats, num_bins=10):
    """Create histogram-like distribution of steps per minute."""
    video_stats = stats['video_stats']
    steps_per_minute_list = [v['steps_per_minute'] for v in video_stats]
    
    min_val = stats['min_steps_per_minute']
    max_val = stats['max_steps_per_minute']
    
    # Create bins
    bins = np.linspace(min_val, max_val, num_bins + 1)
    hist, _ = np.histogram(steps_per_minute_list, bins=bins)
    
    print(f"\n\nDistribution of Steps Per Minute:")
    print("-"*80)
    print(f"{'Range (steps/min)':<25} {'Count':<10} {'Percentage':<15} {'Bar':<30}")
    print("-"*80)
    
    total = len(steps_per_minute_list)
    for i in range(len(hist)):
        range_str = f"{bins[i]:.2f} - {bins[i+1]:.2f}"
        count = hist[i]
        percentage = (count / total) * 100
        bar_length = int(percentage / 2)  # Scale to fit in console
        bar = '█' * bar_length
        print(f"{range_str:<25} {count:<10} {percentage:>6.1f}%        {bar}")
    
    print("-"*80)


def main():
    parser = argparse.ArgumentParser(
        description='Analyze training data to determine steps per minute statistics'
    )
    parser.add_argument(
        '--train_file',
        type=str,
        default='/home/ubuntu/actionformer/goalstep_train_cooking_reduced_descriptions.json',
        help='Path to training JSON file'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output JSON file for statistics (optional)'
    )
    parser.add_argument(
        '--show_videos',
        action='store_true',
        help='Show detailed statistics for individual videos'
    )
    parser.add_argument(
        '--show_distribution',
        action='store_true',
        help='Show distribution histogram'
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=10,
        help='Number of videos to show in detailed view'
    )
    
    args = parser.parse_args()
    
    # Check if file exists
    if not Path(args.train_file).exists():
        print(f"Error: Training file not found: {args.train_file}")
        return
    
    # Analyze data
    stats = analyze_training_data(args.train_file)
    
    # Print statistics
    print_statistics(stats)
    
    # Show distribution if requested
    if args.show_distribution:
        create_distribution_bins(stats)
    
    # Show individual videos if requested
    if args.show_videos:
        print_video_details(stats, sort_by='steps_per_minute', limit=args.limit)
        print_video_details(stats, sort_by='duration', limit=args.limit)
        print_video_details(stats, sort_by='num_steps', limit=args.limit)
    
    # Save to file if requested
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(stats, f, indent=2)
        print(f"\n✓ Statistics saved to: {args.output}")
    
    print("\n" + "="*80)


if __name__ == '__main__':
    main()
