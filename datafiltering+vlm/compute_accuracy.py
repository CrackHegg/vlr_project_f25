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

def compute_accuracy(predictions_dir):
    """
    Compute accuracy metrics by reading all text files in the directory.
    """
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
    
    for txt_file in sorted(txt_files):
        try:
            with open(txt_file, 'r') as f:
                lines = [line.strip() for line in f.readlines() if line.strip()]
            
            if len(lines) < 2:
                errors.append(f"{txt_file.name}: Expected 2 lines, found {len(lines)}")
                continue
            
            predicted_step = lines[0]
            ground_truth_step = lines[1]
            
            # Parse predicted and ground truth
            pred_verb, pred_object = parse_step(predicted_step)
            gt_verb, gt_object = parse_step(ground_truth_step)
            
            # Compare
            verb_match = pred_verb.lower() == gt_verb.lower()
            object_match = pred_object.lower() == gt_object.lower()
            combined_match = verb_match and object_match
            
            if verb_match:
                verb_correct += 1
            if object_match:
                object_correct += 1
            if combined_match:
                combined_correct += 1
                print(f"Correct: {predicted_step} -> {ground_truth_step}")
            
            total += 1
            
        except Exception as e:
            errors.append(f"{txt_file.name}: {str(e)}")
    
    # Calculate accuracies
    verb_accuracy = (verb_correct / total * 100) if total > 0 else 0
    object_accuracy = (object_correct / total * 100) if total > 0 else 0
    combined_accuracy = (combined_correct / total * 100) if total > 0 else 0
    
    # Print results
    print(f"Total files processed: {total}")
    print(f"\nAccuracy Results:")
    print(f"  Verb accuracy:     {verb_correct}/{total} = {verb_accuracy:.2f}%")
    print(f"  Object accuracy:   {object_correct}/{total} = {object_accuracy:.2f}%")
    print(f"  Combined accuracy: {combined_correct}/{total} = {combined_accuracy:.2f}%")
    
    if errors:
        print(f"\nErrors encountered ({len(errors)} files):")
        for error in errors[:10]:  # Show first 10 errors
            print(f"  - {error}")
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more errors")

if __name__ == "__main__":
    # Get the directory path relative to script location
    script_dir = Path(__file__).parent
    predictions_dir = script_dir / "gemini_predictions_flash+flashlite" / "steps"
    
    compute_accuracy(predictions_dir)

