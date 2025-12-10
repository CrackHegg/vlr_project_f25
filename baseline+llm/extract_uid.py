import json

INPUT = r"C:\Users\giftl\OneDrive\Documents\16824\ego_4d\ego4d_actionformer_annotations.json"
OUTPUT = r"C:\Users\giftl\OneDrive\Documents\16824\ego_4d\uids.txt"

with open(INPUT, "r") as f:
    data = json.load(f)

uids = list(data["database"].keys())

with open(OUTPUT, "w") as f:
    for uid in uids:
        f.write(uid + "\n")

print(f"Saved {len(uids)} UIDs to {OUTPUT}")
