from google import genai
import os.path as osp
import os
import time
import glob
import re

# The client gets the API key from the environment variable `GEMINI_API_KEY`.
client = genai.Client()

# model = "gemini-2.5-flash-lite"
model = "gemini-2.5-flash"


prompt = (
    "You are being given a video of a step from a egocentric video of someone preparing a meal. "
    "Your task is to identify the substeps of the step being performed. "
    "You should identify all important substeps of the step being performed in sequential order. "
    "Your response should ONLY include a list of substeps in the format of {verb} {object}, "
    "where the verb is an action from the provided substep action bank and the object is the object being acted on. "
    "Each substep should be separated by a new line. "
    "Do not include any other text in your response."
    )

prompt2 = (
    "Use the list of substeps you identified to determine what step the person is performing in the video. "
    "Your response should ONLY include a single step in the format {verb} {object}, "
    "where the verb is an action from the new provided step action bank and the object is the key object being acted on in the step. "
    "All substeps in the list you identified may or may not be important for the step being performed, "
    "so you should only consider the substeps that seem relevant or related in your reasoning about what the step is. "
    "Your reasoning about what the step is should center on why the particular substeps are being performed (e.g. what is the high level task). "
    "For example, if the substeps given are `turn_on oven`, `place chicken`, `turn_on burner`, and `heat pot`, "
    "an appropriate step in as your response might be `roast chicken`. "
    "Do not include any other text in your response."
)

# Create output directories if they don't exist
substeps_dir = "/home/kpputhuveetil/git/goalstep/gemini_predictions/substeps"
steps_dir = "/home/kpputhuveetil/git/goalstep/gemini_predictions/steps"
os.makedirs(substeps_dir, exist_ok=True)
os.makedirs(steps_dir, exist_ok=True)

# Upload action banks once (they can be reused across all videos)
print("Uploading substep action bank...")
substep_action_bank = client.files.upload(file="/home/kpputhuveetil/git/goalstep/substep_action_bank.md")
print("Substep Action Bank Upload Status:", substep_action_bank.state.name)

print("Uploading step action bank...")
step_action_bank = client.files.upload(file="/home/kpputhuveetil/git/goalstep/step_action_bank.md")
print("Step Action Bank Upload Status:", step_action_bank.state.name)

# Find all video files in extracted_segments directory
extracted_segments_dir = "/home/kpputhuveetil/git/goalstep/extracted_segments_720p"
video_files = glob.glob(osp.join(extracted_segments_dir, "**", "*.mp4"), recursive=True)

print(f"\nFound {len(video_files)} video files to process\n")

# Process each video with a fresh context window
for idx, video_path in enumerate(video_files, 1):
    video_filename = osp.basename(video_path)
    video_basename = osp.splitext(video_filename)[0]  # Remove .mp4 extension
    
    # Check if step prediction file already exists
    steps_filepath = osp.join(steps_dir, f"{video_basename}_step.txt")
    if osp.exists(steps_filepath):
        print(f"\nSkipping video {idx}/{len(video_files)}: {video_filename} (step prediction already exists)")
        continue
    
    print(f"\n{'='*80}")
    print(f"Processing video {idx}/{len(video_files)}: {video_filename}")
    print(f"{'='*80}\n")
    
    try:
        # Upload video file (fresh upload for each video ensures fresh context)
        print(f"Uploading video file: {video_path}")
        video_file = client.files.upload(file=video_path)
        
        print("Video File Upload Status:", video_file.state.name)
        while video_file.state.name == "PROCESSING":
            print('Waiting for video file to be processed...')
            time.sleep(10)
            video_file = client.files.get(name=video_file.name)
        print("Video File Upload Status:", video_file.state.name)
        
        # Generate substeps (fresh API call for each video) with retry logic
        print("\nGenerating substeps...")
        response = None
        for attempt in range(5):
            try:
                response = client.models.generate_content(
                    model=model, contents=[prompt, substep_action_bank, video_file]
                )
                break  # Success, exit retry loop
            except Exception as e:
                if attempt < 4:  # Not the last attempt
                    print(f"Error generating substeps (attempt {attempt + 1}/5): {e}")
                    print(f"Retrying in {2 ** attempt} seconds...")
                    time.sleep(2 ** attempt)  # Exponential backoff
                else:
                    print(f"Failed to generate substeps after 5 attempts: {e}")
                    raise  # Re-raise exception if all retries failed
        
        print("Substeps identified:")
        print(response.text)
        
        # Save substeps response to file
        substeps_filepath = osp.join(substeps_dir, f"{video_basename}_substep.txt")
        with open(substeps_filepath, 'w', encoding='utf-8') as f:
            f.write(response.text)
        # print(f"Saved substeps to: {substeps_filepath}")
        
        # Generate step (fresh API call for each video) with retry logic
        print("\nGenerating step...")
        response2 = None
        for attempt in range(5):
            try:
                response2 = client.models.generate_content(
                    model=model, contents=[prompt2, step_action_bank, response.text]
                )
                break  # Success, exit retry loop
            except Exception as e:
                if attempt < 4:  # Not the last attempt
                    print(f"Error generating step (attempt {attempt + 1}/5): {e}")
                    print(f"Retrying in {2 ** attempt} seconds...")
                    time.sleep(2 ** attempt)  # Exponential backoff
                else:
                    print(f"Failed to generate step after 5 attempts: {e}")
                    raise  # Re-raise exception if all retries failed
        
        print("Step identified:", response2.text)
        
        # Extract ground truth step from filename (everything after _seg{number}_ and before .mp4)
        ground_truth_match = re.search(r'_seg\d+_(.+?)\.mp4$', video_filename)
        ground_truth_step = ground_truth_match.group(1) if ground_truth_match else "unknown"
        
        # Save step response to file (with ground truth on second line)
        with open(steps_filepath, 'w', encoding='utf-8') as f:
            f.write(response2.text)
            f.write(f"\n{ground_truth_step}")
        # print(f"Saved step to: {steps_filepath}")
        print(f"Ground truth step: {ground_truth_step}")
        
    except Exception as e:
        print(f"Error processing {video_path}: {e}")
        continue

print(f"\n{'='*80}")
print(f"Completed processing {len(video_files)} videos")
print(f"{'='*80}\n")

