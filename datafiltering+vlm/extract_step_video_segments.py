#!/usr/bin/env python3
"""
Extract video segments from goalstep_val_cooking_reduced_descriptions.json
For each top-level segment in each video, saves a clip corresponding to the start and end times.
Nested segments are ignored.
"""

import json
import os
import subprocess
from pathlib import Path
from typing import Dict, List, Any


def extract_video_segment(
    input_video_path: str,
    output_path: str,
    start_time: float,
    end_time: float,
) -> bool:
    """
    Extract a video segment using ffmpeg.
    
    Args:
        input_video_path: Path to the input video file
        output_path: Path where the output clip should be saved
        start_time: Start time in seconds
        end_time: End time in seconds
    
    Returns:
        True if extraction was successful, False otherwise
    """
    duration = end_time - start_time
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Use ffmpeg to extract the segment
    # -i: input file (must come before -ss for frame-accurate seeking)
    # -ss: start time (after -i for frame-accurate seeking, prevents frozen frames)
    # -t: duration
    # -vf scale: scale video to lower resolution (720p height, maintain aspect ratio)
    # -c:v libx264: video codec for re-encoding
    # -c:a copy: copy audio codec (no re-encoding needed for audio)
    # -avoid_negative_ts make_zero: handle timestamp issues
    try:
        # Place -ss after -i for frame-accurate seeking to prevent frozen frames
        # This is slower but ensures accurate start times
        cmd = [
            'ffmpeg',
            '-i', input_video_path,
            '-ss', str(start_time),  # Frame-accurate seeking (prevents frozen frames)
            '-t', str(duration),
            '-vf', 'scale=-1:720',  # Scale to 720p height, maintain aspect ratio
            '-c:v', 'libx264',  # Re-encode video with H.264 codec
            '-c:a', 'copy',  # Copy audio without re-encoding
            '-avoid_negative_ts', 'make_zero',
            '-y',  # Overwrite output file if it exists
            output_path
        ]
        
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True
        )
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error extracting segment: {e}")
        print(f"Command: {' '.join(cmd)}")
        print(f"stderr: {e.stderr.decode() if e.stderr else 'N/A'}")
        return False
    except FileNotFoundError:
        print("Error: ffmpeg not found. Please install ffmpeg.")
        return False


def get_video_resolution(video_path: str) -> str:
    """
    Get the resolution of a video file using ffprobe.
    
    Args:
        video_path: Path to the video file
    
    Returns:
        Resolution string in format "WIDTHxHEIGHT" or "Unknown" if unable to determine
    """
    try:
        cmd = [
            'ffprobe',
            '-v', 'error',
            '-select_streams', 'v:0',
            '-show_entries', 'stream=width,height',
            '-of', 'csv=s=x:p=0',
            video_path
        ]
        
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
            text=True
        )
        
        resolution = result.stdout.strip()
        if resolution:
            return resolution
        return "Unknown"
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "Unknown"


def sanitize_filename(filename: str) -> str:
    """
    Sanitize a string to be used as a filename.
    """
    # Replace invalid characters with underscores
    invalid_chars = '<>:"/\\|?*'
    for char in invalid_chars:
        filename = filename.replace(char, '_')
    # Remove leading/trailing spaces and dots
    filename = filename.strip(' .')
    return filename


def process_segments(
    video_uid: str,
    video_path: str,
    segments: List[Dict[str, Any]],
    output_dir: str,
    video_idx: int = 0,
    original_resolution: str = "Unknown",
) -> None:
    """
    Process top-level segments and extract video clips (ignores nested segments).
    
    Args:
        video_uid: Unique identifier for the video
        video_path: Path to the video file
        segments: List of segment dictionaries
        output_dir: Base directory for output clips
        video_idx: Index of the video (for naming)
        original_resolution: Original video resolution (e.g., "1920x1080")
    """
    for idx, segment in enumerate(segments):
        start_time = segment.get('start_time')
        end_time = segment.get('end_time')
        step_description = segment.get('step_description', 'unnamed')
        
        if start_time is None or end_time is None:
            print(f"Warning: Segment missing start_time or end_time, skipping")
            continue
        
        if start_time >= end_time:
            print(f"Warning: Invalid time range ({start_time} >= {end_time}), skipping")
            continue
        
        # Create output filename
        safe_description = sanitize_filename(step_description)
        segment_name = f"seg{idx}_{safe_description}"
        
        output_filename = f"{video_uid}_{segment_name}.mp4"
        output_path = os.path.join(output_dir, video_uid, output_filename)
        
        print(f"Extracting: {output_filename} ({start_time:.2f}s - {end_time:.2f}s) [Original: {original_resolution}]")
        
        # Extract the segment
        success = extract_video_segment(video_path, output_path, start_time, end_time)
        
        if success:
            print(f"  ✓ Saved to: {output_path}")
        else:
            print(f"  ✗ Failed to extract segment")


def main():
    # Configuration
    json_file = 'goalstep_train_cooking_reduced_descriptions.json'
    # json_file = 'goalstep_val_cooking_reduced_descriptions.json'
    video_dir = 'data/v2/full_scale'
    output_dir = 'extracted_segments'
    
    # Read JSON file
    print(f"Reading JSON file: {json_file}")
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    videos = data.get('videos', [])
    print(f"Found {len(videos)} videos")

    count = 0
    
    # Process each video
    for video_idx, video in enumerate(videos):
        video_uid = video.get('video_uid')
        if not video_uid:
            print(f"Warning: Video at index {video_idx} missing video_uid, skipping")
            continue
        
        # Find the video file
        video_filename = f"{video_uid}.mp4"
        video_path = os.path.join(video_dir, video_filename)
        
        if not os.path.exists(video_path):
            print(f"Warning: Video file not found: {video_path}, skipping")
            continue
        
        print(f"\n{'='*60}")
        print(f"Processing video {video_idx + 1}/{len(videos)}: {video_uid}")
        print(f"Video path: {video_path}")
        
        # Get video resolution
        original_resolution = get_video_resolution(video_path)
        print(f"Original resolution: {original_resolution}")
        print(f"{'='*60}")
        
        # Process segments
        segments = video.get('segments', [])
        if not segments:
            print(f"  No segments found for this video")
            continue

        count += len(segments)
        
        # process_segments(
        #     video_uid,
        #     video_path,
        #     segments,
        #     output_dir,
        #     video_idx,
        #     original_resolution
        # )
    
    print(f"\n{'='*60}")
    print("Extraction complete!")
    print(f"Output directory: {output_dir}")
    print(f"{'='*60}")
    print(f"Total number of segments: {count}")


if __name__ == '__main__':
    main()

