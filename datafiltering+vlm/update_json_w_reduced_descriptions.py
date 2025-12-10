import json
from colorama import Fore, Style
import os.path as osp

condition = 'train'
# condition = 'val'

processed_split_json_file = f"goalstep_{condition}_cooking_processed.json"

output_dir = "/home/kpputhuveetil/git/goalstep"

with open(osp.join(output_dir, processed_split_json_file), 'r') as f:
    data = json.load(f)
# ignore_list = []

uids_full_split_set = set()
goal_categories = []

# Collect processed videos
processed_videos = []

i = 0

with open(f'reduced_{condition}_step_descriptions.txt', 'r') as f:
    lines = f.readlines()
# Remove newline characters from each line
if condition == "train":
    step_descriptions = [' '.join(line.strip().split(" ")[1:]) for line in lines]
elif condition == "val":
    step_descriptions = [line.strip() for line in lines]

with open(f'reduced_{condition}_substep_descriptions.txt', 'r') as f:
    lines = f.readlines()
# Remove newline characters from each line
if condition == "train":
    substep_descriptions = [' '.join(line.strip().split(" ")[1:]) for line in lines]
elif condition == "val":
    substep_descriptions = [line.strip() for line in lines]

# print(step_descriptions)
# print(substep_descriptions)
print(len(step_descriptions), len(substep_descriptions))

step_idx = 0
substep_idx = 0
if 'videos' in data:
    for video in data['videos']:

        # print(i, ' | ', video['video_uid'], ' | ',video['goal_category'], ' | ', video['goal_description'])
        print(i, ' | ', video['video_uid'], ' | ',video['goal_category'])
        i += 1

        # print("Number of substeps: ", len(video['segments']))
        video_copy = video.copy()

        processed_steps = []
        for step in video['segments']:

            step_copy = step.copy()
            step_copy['step_description'] = step_descriptions[step_idx]
            step_idx += 1

            print("     ", step_copy['step_description'])


            processed_substeps = []
            for substep in step['segments']:            

                substep_copy = substep.copy()
                substep_copy['step_description'] = substep_descriptions[substep_idx]
                substep_idx += 1

                print("          ", substep_copy['step_description'])
                processed_substeps.append(substep_copy)

            step_copy['segments'] = processed_substeps
            processed_steps.append(step_copy)

        video_copy['segments'] = processed_steps
        processed_videos.append(video_copy)

        # if not ignored: break

output_path = processed_split_json_file.replace('processed.json', 'reduced_descriptions.json').split('/')[-1]
output_path = osp.join(output_dir, output_path)
output_data = {
    'version': data.get('version', '1.0'),
    'date': data.get('date', ''),
    'description': data.get('description', '') + ' (processed)',
    'split': data.get('split', ''),
    'videos': processed_videos
}

with open(output_path, 'w') as f:
    json.dump(output_data, f, indent=2)
