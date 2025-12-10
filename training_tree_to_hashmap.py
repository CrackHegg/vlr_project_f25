import json
from pathlib import Path
from collections import defaultdict
# ============================
# 1. Input and output paths
# ============================
INPUT_JSON = "/home/ubuntu/actionformer/goalstep_val_cooking_reduced_descriptions.json"   # <-- change to your file
OUTPUT_JSON = "/home/ubuntu/actionformer/substep_to_step_hashmap_validate.json"

def extract_parent_to_children(data):
    mapping = {}

    for video in data["videos"]:
        for parent in video["segments"]:
            parent_name = parent["step_description"].strip()

            # Initialize list for this parent
            if parent_name not in mapping:
                mapping[parent_name] = []

            # Extract substeps
            if "segments" in parent:
                for child in parent["segments"]:
                    child_name = child["step_description"].strip()
                    mapping[parent_name].append(child_name)

    return mapping


if __name__ == "__main__":
    with open(INPUT_JSON, "r") as f:
        data = json.load(f)

    hashmap = extract_parent_to_children(data)

    # Remove duplicates (optional)
    for k in hashmap:
        hashmap[k] = list(dict.fromkeys(hashmap[k]))

    # Save
    with open(OUTPUT_JSON, "w") as f:
        json.dump(hashmap, f, indent=2)

    print("Saved:", OUTPUT_JSON)