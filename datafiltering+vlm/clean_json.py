import json
from colorama import Fore, Style
import os.path as osp

# split_json_path = "data/v2/annotations/goalstep_train_cooking.json"
split_json_path = "data/v2/annotations/goalstep_val_cooking.json"

output_dir = "/home/kpputhuveetil/git/goalstep"

with open(split_json_path, 'r') as f:
    data = json.load(f)

# irrelevant videos (mislabeled as cooking), have no subsubsteps
ignore_list = [
    "94e8fb8f-ecf5-409c-940b-a5c966ea2837", # mislabeled, no subsubsteps
    "0fcf23a0-fc53-4378-9a99-18c4f109f659", # no subsubsteps
    "8253ab0b-51ab-4168-8c63-3bb179be485a", # no subsubsteps
    "35ab724d-5dba-4094-927b-e7bc5ad8cf41", # mislabeled, no subsubsteps
    "bb2297d3-91b7-4ec4-b39b-cc64694929db", # most content is not cooking
    "04ac4c40-22fd-42aa-a7f0-ee597ffb7058", # most content is not cooking
    "3a158275-c4c2-4bde-a186-788341e43ed4", # most content is not cooking
    "f33dd5b7-ac69-4082-b152-a2db14b3a8cf", # mislabeled
    "47078bd8-6b58-458c-8c34-8d905e21079a", # mislabeled
    "80a88fcb-8f4e-470d-bdff-1907852b49aa", # under specified substeps
    "6bb4a311-a05b-413e-879c-1c30809e62d4", # no subsubsteps
    ]

# ignore_list = []

uids_full_split_set = set()
goal_categories = []

# Collect processed videos
processed_videos = []

i = 0

all_goal_descriptions = []

goal_descrition_index = 0

if 'videos' in data:
    for video in data['videos']:

        # print(i, ' | ', video['video_uid'], ' | ',video['goal_category'], ' | ', video['goal_description'])
        print(i, ' | ', video['video_uid'], ' | ',video['goal_category'])
        i += 1
        if video['video_uid'] in ignore_list: continue

        # trim out irrelevant fields
        video_copy = video.copy()
        for key in video.keys():
            if key not in ["video_uid", "start_time", "end_time", "goal_category", "goal_description", "segments"]:
                del video_copy[key]


        print("Number of substeps: ", len(video['segments']))

        any_subsubsteps = False

        processed_substeps = []
        for substep in video['segments']:
            print("     ", substep['step_description'])
            all_goal_descriptions.append(f"{goal_descrition_index}: {substep['step_description']}")
            goal_descrition_index += 1
            # trim out irrelevant substep fields
            substep_copy = substep.copy()
            for key in substep.keys():
                if key not in ["start_time", "end_time", "step_description", "segments"]:
                    del substep_copy[key]

            processed_subsubsteps = []
            for subsubstep in substep['segments']:
                any_subsubsteps = True
                print("          ", subsubstep['step_description'])

                # trim out irrelevant subsubstep fields
                subsubstep_copy = subsubstep.copy()
                for key in subsubstep.keys():
                    if key not in ["start_time", "end_time", "step_description"]:
                        del subsubstep_copy[key]
                    subsubstep_copy['step_description'] = subsubstep_copy['step_description'].replace('\n', '')
                    # all_goal_descriptions.append(subsubstep_copy['step_description'])
                all_goal_descriptions.append(f"{goal_descrition_index}: {subsubstep_copy['step_description']}")
                goal_descrition_index += 1
                processed_subsubsteps.append(subsubstep_copy)

            substep_copy['segments'] = processed_subsubsteps

            # only retain substeps with subsubsteps
            if len(processed_subsubsteps) != 0:
                processed_substeps.append(substep_copy)

        video_copy['segments'] = processed_substeps

        # skip videos with no subsubsteps
        if len(video_copy['segments']) == 0:
            print(f"{Fore.RED}NO SUBSUBSTEPS FOUND{Style.RESET_ALL}, removing video")
            continue


        # if not any_subsubsteps:
        #     print(f"{Fore.RED}NO SUBSUBSTEPS FOUND{Style.RESET_ALL}")
        # else:
        #     print(f"{Fore.GREEN}Subsubsteps found{Style.RESET_ALL}")
        # if i > 6: break
        print()

        processed_videos.append(video_copy)

        # if not ignored: break

# Save processed data to a new JSON file
output_path = split_json_path.replace('.json', '_processed.json').split('/')[-1]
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

print(f"\n{Fore.GREEN}Saved {len(processed_videos)} videos to {output_path}{Style.RESET_ALL}")

# # Save all_goal_descriptions to a text file
# descriptions_output_path = split_json_path.replace('.json', '_goal_descriptions.txt').split('/')[-1]
# descriptions_output_path = osp.join(output_dir, descriptions_output_path)
# with open(descriptions_output_path, 'w') as f:
#     for description in all_goal_descriptions:
#         f.write(description + '\n')

# print(f"{Fore.GREEN}Saved {len(all_goal_descriptions)} goal descriptions to {descriptions_output_path}{Style.RESET_ALL}")