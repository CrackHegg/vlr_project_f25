#!/usr/bin/env python3
"""
Script to format ablation results with predicted and ground truth steps.
Output format: <predicted step>, <ground truth step>
"""

import json


def format_results(results_file, ground_truth_file, output_file):
    """
    Read results and ground truth, then write formatted output.
    
    Args:
        results_file: Path to the ablation results JSON file
        ground_truth_file: Path to the segment ground truth JSON file
        output_file: Path to the output text file
    """
    # Load the results
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    # Load ground truth
    with open(ground_truth_file, 'r') as f:
        ground_truth = json.load(f)
    
    # Open output file
    with open(output_file, 'w') as f:
        # Process each prediction in order
        for prediction in results['predictions']:
            predicted_step = prediction['predicted_action']
            gt_step = prediction['ground_truth']
            
            # Write in the format: <predicted step>, <ground truth step>
            f.write(f"{predicted_step}, {gt_step}\n")
    
    print(f"Formatted {len(results['predictions'])} results to {output_file}")


if __name__ == "__main__":
    results_file = "ablation_results/no_banks_results.json"
    ground_truth_file = "segment_ground_truth.json"
    output_file = "ablation_results/no_banks_formatted.txt"
    
    format_results(results_file, ground_truth_file, output_file)
