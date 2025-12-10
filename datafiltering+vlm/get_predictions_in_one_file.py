#!/usr/bin/env python3
"""
Compute accuracy metrics for step predictions.
Reads all text files in gemini_predictions_flash+flashlite/steps directory.
Each file contains:
  - First line: predicted step in format "{verb} {object}"
  - Second line: ground truth step in format "{verb} {object}"
Computes accuracy for verb matching, object matching, and combined matching.
"""

import os
from pathlib import Path

def parse_step(step_str):
    """
    Parse a step string in format "{verb} {object}" into verb and object.
    Returns (verb, object) tuple.
    """
    step_str = step_str.strip()
    parts = step_str.split(maxsplit=1)
    if len(parts) == 1:
        # Only verb, no object
        return parts[0], ""
    elif len(parts) == 2:
        return parts[0], parts[1]
    else:
        # More than one space - verb is first word, object is the rest
        return parts[0], " ".join(parts[1:])

def parse_predictions(predictions_dir):

    predictions_path = Path(predictions_dir)
    
    if not predictions_path.exists():
        raise FileNotFoundError(f"Directory not found: {predictions_dir}")
    
    # Collect all text files
    txt_files = list(predictions_path.glob("*.txt"))
    
    if not txt_files:
        print(f"No .txt files found in {predictions_dir}")
        return
    
    verb_correct = 0
    object_correct = 0
    combined_correct = 0
    total = 0
    
    errors = []
    
    # Open output file for writing
    output_file = predictions_path.parent.parent / "results_kavya.txt"
    
    with open(output_file, 'w') as out_f:
        for txt_file in sorted(txt_files):
            try:
                with open(txt_file, 'r') as f:
                    lines = [line.strip() for line in f.readlines() if line.strip()]
                
                if len(lines) < 2:
                    errors.append(f"{txt_file.name}: Expected 2 lines, found {len(lines)}")
                    continue
                
                predicted_step = lines[0]
                ground_truth_step = lines[1]
                
                result_in = f"{predicted_step}, {ground_truth_step}"
                out_f.write(result_in + "\n")

                
            except Exception as e:
                errors.append(f"{txt_file.name}: {str(e)}")
    
    print(f"Results saved to {output_file}")


if __name__ == "__main__":
    # Get the directory path relative to script location
    script_dir = Path(__file__).parent
    predictions_dir = script_dir / "gemini_predictions_flash+flashlite" / "steps"
    
    parse_predictions(predictions_dir)

