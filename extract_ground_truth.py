import os
import json
import re

ROOT = "segment_features"
OUTFILE = "segment_ground_truth.json"


def extract_label(fname):
    """
    Extracts the text after _segX_ and before _feat.npy
    """
    # Remove the trailing "_feat.npy"
    base = fname.replace("_feat.npy", "")

    # Find `_segX_`
    m = re.search(r"_seg(\d+)_", base)
    if not m:
        return None, None

    seg_idx = int(m.group(1))

    # Everything after `_segX_`
    after = base.split(f"_seg{seg_idx}_", 1)[1]

    # Normalize label spacing
    label = after.strip().lower()
    return seg_idx, label


final_map = {}

# Scan every UID folder
for uid in sorted(os.listdir(ROOT)):
    uid_path = os.path.join(ROOT, uid)
    if not os.path.isdir(uid_path):
        continue

    print(f"\nProcessing UID: {uid}")
    uid_dict = {}

    # List all files inside the UID directory
    for f in sorted(os.listdir(uid_path)):
        if not f.endswith("_feat.npy"):
            continue

        seg_idx, label = extract_label(f)
        if seg_idx is None:
            print(f"  WARNING: Could not parse: {f}")
            continue

        uid_dict[str(seg_idx)] = label
        print(f"  seg{seg_idx}: {label}")

    # Sort by numerical segment order
    uid_dict = {k: uid_dict[k] for k in sorted(uid_dict, key=lambda x: int(x))}
    final_map[uid] = uid_dict

# Save output
with open(OUTFILE, "w") as f:
    json.dump(final_map, f, indent=2)

print(f"\nDone! Saved to {OUTFILE}")
