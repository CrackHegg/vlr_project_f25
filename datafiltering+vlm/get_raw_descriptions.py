import json
from colorama import Fore, Style
import os.path as osp

processed_split_json_file = "goalstep_train_cooking_processed.json"
# processed_split_json_file = "goalstep_val_cooking_processed.json"

output_dir = "/home/kpputhuveetil/git/goalstep"

with open(osp.join(output_dir, processed_split_json_file), 'r') as f:
    data = json.load(f)
# ignore_list = []

uids_full_split_set = set()
goal_categories = []

# Collect processed videos
processed_videos = []

i = 0

step_descriptions = []
substep_descriptions = []

step_idx = 0
substep_idx = 0

if 'videos' in data:
    for video in data['videos']:

        # print(i, ' | ', video['video_uid'], ' | ',video['goal_category'], ' | ', video['goal_description'])
        print(i, ' | ', video['video_uid'], ' | ',video['goal_category'])
        i += 1

        # print("Number of substeps: ", len(video['segments']))

        for step in video['segments']:
            print("     ", step['step_description'])
            step_descriptions.append(f"{step_idx}: {step['step_description']}")
            step_idx += 1

            for substep in step['segments']:            
                print("          ", substep['step_description'])

                substep_descriptions.append(f"{substep_idx}: {substep['step_description']}")
                substep_idx += 1

        # if not ignored: break

#Save all_goal_descriptions to a text file
descriptions_output_path = processed_split_json_file.replace('processed.json', 'raw_step_descriptions.txt').split('/')[-1]
descriptions_output_path = osp.join(output_dir, descriptions_output_path)
with open(descriptions_output_path, 'w') as f:
    for description in step_descriptions:
        f.write(description + '\n')

descriptions_output_path = processed_split_json_file.replace('processed.json', 'raw_substep_descriptions.txt').split('/')[-1]
descriptions_output_path = osp.join(output_dir, descriptions_output_path)
with open(descriptions_output_path, 'w') as f:
    for description in substep_descriptions:
        f.write(description + '\n')

print(f"{Fore.GREEN}Saved {len(step_descriptions)} step descriptions to {descriptions_output_path}{Style.RESET_ALL}")
print(f"{Fore.GREEN}Saved {len(substep_descriptions)} substep descriptions to {descriptions_output_path}{Style.RESET_ALL}")