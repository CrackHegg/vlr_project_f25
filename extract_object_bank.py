"""
Extract object bank from goalstep_train_cooking_reduced_descriptions.json
Only extracts objects from step-level descriptions, not substep-level.
"""

import json
import re
from collections import Counter

def extract_objects_from_step_description(step_desc):
    """
    Extract object names from step descriptions.
    Format is simply: "{verb} {noun}" where noun is the object.
    Example: "prepare chicken" -> "chicken"
    """
    # Split on first space to separate verb from noun
    parts = step_desc.strip().split(maxsplit=1)
    
    if len(parts) == 2:
        # Second part is the object/noun
        return [parts[1]]
    elif len(parts) == 1:
        # If only one word, might be just an object
        return [parts[0]]
    
    return []


def extract_object_bank(json_file):
    """Extract all unique objects from step-level descriptions."""
    
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    object_counter = Counter()
    step_examples = {}  # Store example step descriptions for each object
    
    # Iterate through all videos
    for video in data.get('videos', []):
        video_uid = video.get('video_uid', 'unknown')
        
        # Iterate through segments (steps)
        for segment in video.get('segments', []):
            step_desc = segment.get('step_description', '')
            
            if step_desc:
                # Extract objects from this step description
                objects = extract_objects_from_step_description(step_desc)
                
                for obj in objects:
                    object_counter[obj] += 1
                    if obj not in step_examples:
                        step_examples[obj] = {
                            'step_description': step_desc,
                            'video_uid': video_uid
                        }
    
    return object_counter, step_examples


def main():
    input_file = '/home/ubuntu/actionformer/goalstep_train_cooking_reduced_descriptions.json'
    output_file = '/home/ubuntu/actionformer/object_bank.json'
    output_txt = '/home/ubuntu/actionformer/object_bank.txt'
    
    print(f"Reading from: {input_file}")
    
    object_counter, step_examples = extract_object_bank(input_file)
    
    print(f"\nExtracted {len(object_counter)} unique objects")
    
    # Sort alphabetically
    sorted_objects = sorted(object_counter.keys())
    
    # Save to JSON (just a list)
    with open(output_file, 'w') as f:
        json.dump(sorted_objects, f, indent=2)
    
    print(f"✓ Saved JSON to: {output_file}")
    
    # Save to text file (one per line)
    with open(output_txt, 'w') as f:
        for obj in sorted_objects:
            f.write(f"{obj}\n")
    
    print(f"✓ Saved text to: {output_txt}")
    print(f"\nTotal unique objects: {len(sorted_objects)}")


if __name__ == '__main__':
    main()
