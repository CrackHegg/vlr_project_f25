import os
import re
import json
import subprocess

# ============================
# USER CONFIG
# ============================
INPUT_DIR = "extracted_segments"                # folder with subfolders of MP4s
OUTPUT_DIR = "flat_omnivore_features_validation"            # where all omnivore features will go
ID_MAP_FILE = "id_to_label_omnivore_validation.json"        # integer → label map
OMNIVORE_SCRIPT = "omnivore/extract_features.py"  # your extractor script
# ============================

os.makedirs(OUTPUT_DIR, exist_ok=True)

# mapping label → id
label_to_id = {}
id_to_label = {}
next_id = 0

# regex to extract label from filename (everything before last underscore + digits)
pattern = re.compile(r"(.+?)_\d+\.(mp4|MP4|mkv|MOV|mov)$")


def get_label(filename):
    """Extract the action label from filename."""
    m = pattern.match(filename)
    if not m:
        # fallback: strip extension
        return os.path.splitext(filename)[0]
    return m.group(1)


# ============================
# MAIN LOOP
# ============================
for root, dirs, files in os.walk(INPUT_DIR):
    for f in files:
        if not f.lower().endswith((".mp4", ".mov", ".mkv")):
            continue

        full_path = os.path.join(root, f)
        label = get_label(f)

        # assign ID if new
        if label not in label_to_id:
            label_to_id[label] = next_id
            id_to_label[str(next_id)] = label
            next_id += 1

        action_id = label_to_id[label]

        # output feature path
        out_name = f"{action_id}_{label}_{f}".replace(" ", "_")
        out_path = os.path.join(OUTPUT_DIR, out_name + ".npy")

        # run your omnivore extractor
        cmd = [
            "python3", OMNIVORE_SCRIPT,
            "--input", full_path,
            "--output", out_path
        ]

        print("▶ Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)

# save id map
with open(ID_MAP_FILE, "w") as f:
    json.dump(id_to_label, f, indent=2)

print("\n==============================")
print("DONE!")
print(f"Features saved to: {OUTPUT_DIR}")
print(f"Label map saved to: {ID_MAP_FILE}")
print("==============================")
