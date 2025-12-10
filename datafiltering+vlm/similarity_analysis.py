from google import genai
import os.path as osp
import os
import time
import glob
import re
import csv

# The client gets the API key from the environment variable `GEMINI_API_KEY`.
client = genai.Client()

model = "gemini-2.5-flash-lite"
# model = "gemini-2.5-flash"


prompt = (
    "You given a predicted step and a ground truth step seperated by a comma. For both the steps, "
    "the first word is the verb and the second word is the object. "
    "Your task is to determine how semantically similar the two verbs, the two objects, "
    "and the total steps are to each other. "
    "Your reponse should only include a sequence of three numbers that are either 0 or 1, separated by commas. "
    "The first number is the similarity between the two verbs, the second number is the similarity between the two objects, "
    "and the third number is the similarity between the total steps. "
    "Here are a couple of examples: "
    "1. Input: `chop apple, prepare apple`, Response: `1, 1, 1`"
    "2. Input: `grate apple, peel banana`, Response: `0, 0, 0`"
    "3. Input: `chop meat, cut chicken`, Response: `1, 1, 1`"
    "4. Input: `clear area, declutter items `, Response: `1, 0, 1`"
    "5. Input: `setup utensils, set_up utensils`, Response: `1, 1, 1`"
    "Do not include any other text in your response."
    )

responses = []

# name = 'ryan'
# name = 'hudson
name = 'kavya'

results_file = f'results_{name}.txt'
output_file = f'results_{name}_similarity.csv'

with open(results_file, 'r') as f:
    lines = f.readlines()

# Open CSV file for writing
with open(output_file, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    # Write header row
    writer.writerow(['predicted_step', 'ground_truth_step', 'verb_similarity', 'object_similarity', 'total_similarity'])
    
    for line in lines:
        result_in = line.strip()
        # Split input into predicted and ground truth steps
        parts = result_in.split(',', 1)
        predicted_step = parts[0].strip() if len(parts) > 0 else ''
        ground_truth_step = parts[1].strip() if len(parts) > 1 else ''
        
        response = client.models.generate_content(
            model=model, contents=[prompt, result_in]
        )
        print(response.text)
        responses.append(response.text)
        
        # Split response into three similarity scores
        response_parts = response.text.strip().split(',')
        verb_similarity = response_parts[0].strip() if len(response_parts) > 0 else ''
        object_similarity = response_parts[1].strip() if len(response_parts) > 1 else ''
        total_similarity = response_parts[2].strip() if len(response_parts) > 2 else ''
        
        # Write to CSV on each iteration
        writer.writerow([predicted_step, ground_truth_step, verb_similarity, object_similarity, total_similarity])

        time.sleep(1)
