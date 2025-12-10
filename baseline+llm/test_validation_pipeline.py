#!/usr/bin/env python3
"""
Test script for the validation pipeline with a single video
"""

import subprocess
import sys

def main():
    cmd = [
        "python", "prompt_pipeline_validation.py",
        "--validation_file", "goalstep_val_cooking_reduced_descriptions.json",
        "--pipeline_outputs_dir", "pipeline_outputs",
        "--output", "validation_predictions_test.json",
        "--model", "gpt-5",
        "--max_videos", "1"
    ]
    
    print("Running validation pipeline test with 1 video...")
    print(f"Command: {' '.join(cmd)}\n")
    
    result = subprocess.run(cmd, cwd="/home/ubuntu/actionformer")
    sys.exit(result.returncode)

if __name__ == "__main__":
    main()
