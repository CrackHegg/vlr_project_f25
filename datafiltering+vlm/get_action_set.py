# Read from reduced_goal_descriptions.txt and save each line to a list

condition = 'train'
# condition = 'val'

with open(f'reduced_{condition}_step_descriptions.txt', 'r') as f:
    lines = f.readlines()

# Remove newline characters from each line
if condition == "train":
    step_actions = [line.strip().split(" ")[1] for line in lines]
elif condition == "val":
    step_actions = [line.strip().split(" ")[0] for line in lines]

# lines now contains all lines from the file
# print(step_actions)
# print(len(step_actions))
print('Step actions:')
unique_step_actions = list(set(step_actions)) # unique actions
print(unique_step_actions)
# for step_action in unique_step_actions:
#     print(step_action)

print(len(unique_step_actions))


# Read from reduced_goal_descriptions.txt and save each line to a list
with open(f'reduced_{condition}_substep_descriptions.txt', 'r') as f:
    lines = f.readlines()

# Remove newline characters from each line
if condition == "train":
    substep_actions = [line.strip().split(" ")[1] for line in lines]
elif condition == "val":
    substep_actions = [line.strip().split(" ")[0] for line in lines]

# lines now contains all lines from the file
# print(step_actions)
# print(len(step_actions))
print()
print('Substep actions:')
unique_substep_actions = list(set(substep_actions)) # unique actions
print(unique_substep_actions)
# for step_action in unique_step_actions:
#     print(step_action)

print(len(unique_substep_actions))