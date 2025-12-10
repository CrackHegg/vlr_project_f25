import json

# split_json_path = "data/v2/annotations/goalstep_train_cooking.json"
split_json_path = "data/v2/annotations/goalstep_val_cooking.json"

with open(split_json_path, 'r') as f:
    data = json.load(f)

uids_full_split_set = set()
goal_categories = []
if 'videos' in data:
    for video in data['videos']:
        print(video['video_uid'], ' | ',video['goal_category'])
        goal_categories.append(video['goal_category'])

# print(set(goal_categories))

print()

count_dict = {i:goal_categories.count(i) for i in goal_categories}
for key, value in count_dict.items():
    print(value, key)