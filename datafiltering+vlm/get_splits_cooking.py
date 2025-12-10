import json


# load all uids for videos from ego4d goalstep cooking videos
uids_full_cooking_set = []
with open("ego4d_subset_ids.txt", 'r') as f:
    for line in f:
        uid = line.strip()
        if uid:  # Skip empty lines
            uids_full_cooking_set.append(uid)
uids_full_cooking_set = set(uids_full_cooking_set)

# load all uids for one of the goalstep splits
# split_json_path = "data/v2/annotations/goalstep_train.json"
split_json_path = "data/v2/annotations/goalstep_val.json"

with open(split_json_path, 'r') as f:
    data = json.load(f)

uids_full_split_set = set()
if 'videos' in data:
    for video in data['videos']:
        if 'video_uid' in video:
            uids_full_split_set.add(video['video_uid'])

# find intersection of the two sets to get cooking videos associated with a given split
uids_split_cooking_set = sorted(list(uids_full_cooking_set & uids_full_split_set))

print(f"Found {len(uids_full_cooking_set)} total UIDs in full cooking set")
print(f"Found {len(uids_full_split_set)} total UIDs in full split set")
print()
print(f"Found {len(uids_split_cooking_set)} matching UIDs in both sets")
print(f"First few matching UIDs: {uids_split_cooking_set[:5]}")

# filter videos to only include those with matching UIDs
uids_split_cooking_set = set(uids_split_cooking_set)  # Convert back to set for faster lookup
filtered_videos = []
if 'videos' in data:
    for video in data['videos']:
        if 'video_uid' in video and video['video_uid'] in uids_split_cooking_set:
            filtered_videos.append(video)

# create new JSON structure with filtered videos
filtered_data = {
    "version": data.get("version", "1.0"),
    "date": data.get("date", ""),
    "description": data.get("description", "") + " (cooking subset)",
    "split": data.get("split", ""),
    "videos": filtered_videos
}

# save to new JSON file
output_path = split_json_path.replace(".json", "_cooking.json")
with open(output_path, 'w') as f:
    json.dump(filtered_data, f, indent=2)

print(f"\nSaved {len(filtered_videos)} filtered videos to {output_path}")


