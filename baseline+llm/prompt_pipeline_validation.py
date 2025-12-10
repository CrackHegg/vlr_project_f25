"""
Validation-Based Prompt Pipeline for Action Prediction
Processes validation set segments and predicts actions based on detected substeps within each segment.
"""

import json
import sys
import time
import os
from typing import List, Dict, Tuple, Any
from dataclasses import dataclass
import openai
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

# Allowed verbs for step-level actions
step_actions = ['mix', 'setup', 'roast', 'stir', 'dispose', 'clear', 'slice', 'heat', 'fry', 'cut', 
                'arrange', 'declutter', 'flip', 'add', 'simmer', 'dice', 'trash', 'divide', 'remove', 
                'garnish', 'saute', 'fold', 'blend', 'shape', 'scoop', 'chop', 'make', 'season', 'clean',
                'cook', 'check', 'wash', 'measure', 'boil', 'set_up', 'flatten', 'lay', 'sort', 'toast', 
                'reduce', 'regulate', 'stir_fry', 'peel', 'roll', 'pound', 'prepare', 'serve', 'bake', 'put', 'wrap']

# Load object bank from JSON file
def load_object_bank(object_bank_file: str = "object_bank.json") -> List[str]:
    """Load object bank from JSON file."""
    if os.path.exists(object_bank_file):
        with open(object_bank_file, 'r') as f:
            return json.load(f)
    else:
        # Fallback to hardcoded list
        return [
            "apple", "apples", "appliances", "area", "asparagus", "avocado", "bag", "bags", "balls", "banana",
            "batter", "beans", "beef", "beetroots", "bin", "blender", "blossom", "board", "bori", "bowl",
            "bread", "breads", "brine", "broccoli", "broth", "burrito", "butter", "cabbage", "cabinet", "cake",
            "can", "carrot", "carrots", "cauliflower", "celery", "cheese", "cherries", "cherry", "chicken", "chickpeas",
            "chili", "chips", "chocolate", "chopsticks", "circles", "clothes", "coconut", "coconuts", "coffee", "computer",
            "condiments", "container", "cook", "cooker", "cookie", "cookies", "cookware", "coriander", "corn", "corndogs",
            "countertop", "cream", "crepe", "cubes", "cucumber", "cup", "custard", "dandelion", "devices", "dirt",
            "dish", "dishes", "dogs", "dough", "dressing", "drink", "dumplings", "egg", "eggplant", "eggs",
            "equipments", "expresso", "extract", "fillet", "filling", "fire", "fish", "flakes", "flatbread", "flavour",
            "floor", "florets", "flour", "flower", "food", "fork", "fruit", "fruits", "garlic", "ginger",
            "gingers", "gourd", "grains", "granola", "grater", "grill", "groceries", "habanero", "hair", "hands",
            "hazelnut", "heat", "ingredient", "ingredients", "items", "jelly", "juice", "kale", "kernels", "kitchen",
            "knife", "lasagna", "layer", "leaves", "leek", "lemon", "lemonade", "lentils", "lettuce", "lime",
            "limewater", "macaroni", "maize", "mango", "meal", "meat", "melon", "milk", "mix", "mixture",
            "mould", "mud", "murukku", "mushroom", "mushrooms", "napkin", "nodes", "noodles", "nuts", "oatmeal",
            "oil", "omelet", "omelette", "onion", "onions", "orange", "other", "oven", "pan", "pancake",
            "pancakes", "pans", "parsley", "particles", "pasta", "paste", "pastries", "pastry", "pattern", "pea",
            "peas", "peel", "pepper", "peppers", "phone", "pie", "pieces", "plate", "plates", "plums",
            "pork", "pot", "potato", "potatoes", "pots", "preparations", "pudding", "pumpkin", "radish", "ramen",
            "rice", "roll", "room", "root", "roux", "rug", "sage", "salad", "salmon", "salsa",
            "salt", "sandwich", "sauce", "sausage", "sausages", "scale", "scissors", "seasoning", "seasonings", "seeds",
            "sheets", "sieve", "sink", "skillet", "skin", "slice", "slices", "smoothie", "snack", "snacks",
            "snaps", "soup", "spice", "spices", "spinach", "spirals", "spread", "sprout", "sprouts", "squash",
            "steak", "steaks", "stew", "stir", "stir-fried", "stir-fry", "stir_fry", "stock", "storage", "stove",
            "stovetop", "strawberry", "sugar", "sweetcorn", "syrup", "table", "tables", "taco", "tahini", "tea",
            "teabag", "though", "tin", "tofu", "tomato", "tomatoes", "tools", "top", "tray", "trouser",
            "turkey", "turmeric", "unspecified", "up", "utensil", "utensils", "vegetabke", "vegetable", "vegetables", "veggies",
            "vermicelli", "vinegar", "wall", "walnuts", "waste", "water", "wheat", "wine", "wrapper", "wrapping",
            "yam", "yoghurt", "zucchini"
        ]

object_bank = load_object_bank()

# One-shot example for demonstration
ONESHOT_EXAMPLE = """
EXAMPLE INPUT:
Ground Truth Segment: {"start_time": 8.69, "end_time": 67.25, "step_description": "stir_fry scallops"}

Detected substeps within time segment:
[
  {"action": "take scallops", "start": 8.69, "stop": 10.5},
  {"action": "put scallops in pan", "start": 10.5, "stop": 12.3},
  {"action": "stir scallops", "start": 12.3, "stop": 52.54},
  {"action": "turn knob", "start": 52.87, "stop": 54.2},
  {"action": "adjust heat", "start": 54.2, "stop": 56.26},
  {"action": "stir scallops", "start": 56.66, "stop": 67.25}
]

EXAMPLE OUTPUT:
{
  "predicted_action": "stir_fry scallops",
  "verb": "stir_fry",
  "object": "scallops",
  "reasoning": "The substeps show taking scallops, putting them in a pan, stirring them multiple times, and adjusting heat. This is clearly a stir-frying action focused on scallops as the main object being cooked."
}

CRITICAL REQUIREMENTS:
- predicted_action MUST be exactly TWO WORDS: one verb + one object (e.g., "stir_fry scallops", "check pasta")
- Format: "<verb> <object>" where verb is from the allowed actions list and object is from the object bank
- Examples of correct format: "cook pasta", "wash utensils", "prepare ingredients", "clean dishes"
- NEVER use more than two words
- Verbs must match the allowed actions list
- Objects must match the allowed object bank
---
"""


# Stage 2: Chain-of-thought prompting to infer action
STAGE2_INFER_ACTION = """You are analyzing detected substeps within a ground truth time segment to predict the high-level action being performed.

{example}

Ground Truth Time Segment:
- Start: {start_time:.2f}s
- End: {end_time:.2f}s
- Duration: {duration:.2f}s

Detected substeps within this time segment ({substep_count} substeps):
{substeps}

ALLOWED VERBS (you MUST use only these verbs):
{allowed_verbs}

ALLOWED OBJECTS (you MUST use only these objects/nouns):
{allowed_objects}

Your task: Analyze the substeps and use chain-of-thought reasoning to determine:
1. What is the PRIMARY action being performed?
2. What is the MAIN object/ingredient being acted upon?
3. Which verb from the allowed list best describes this action?
4. Which object from the object bank best represents what's being manipulated?

Chain-of-thought reasoning guidelines:
- Look for patterns in the substeps (e.g., repeated actions, sequential operations)
- Identify the main ingredient or item being manipulated
- Consider the overall goal suggested by the sequence
- Choose the most specific verb and object that capture the essence of the activity

CRITICAL OUTPUT REQUIREMENTS:
- predicted_action MUST be EXACTLY TWO WORDS: "<verb> <object>"
- First word: verb from the ALLOWED VERBS list
- Second word: object from the ALLOWED OBJECTS list
- Example outputs: "stir_fry scallops", "check pasta", "add salt", "wash dishes"
- NEVER use more than two words
- Output ONLY valid JSON - no explanations outside the JSON structure

Output format (JSON only):
{{
  "predicted_action": "<verb> <object>",
  "verb": "<verb from allowed list>",
  "object": "<object from object bank>",
  "reasoning": "<your chain-of-thought explanation of why you chose this verb and object>"
}}

Output:"""


@dataclass
class SegmentPrediction:
    """Result for a single ground truth segment."""
    video_uid: str
    segment_idx: int
    gt_start: float
    gt_end: float
    gt_description: str
    predicted_action: str
    predicted_verb: str
    predicted_object: str
    reasoning: str
    num_substeps: int
    substeps: List[Dict]
    stage_latency: float
    error: str = ""


@dataclass
class ValidationResult:
    """Overall validation results."""
    predictions: List[SegmentPrediction]
    total_segments: int
    total_latency: float
    avg_latency_per_segment: float
    errors: List[str]


def call_llm(
    prompt: str,
    model: str = "gpt-5",
    max_completion_tokens: int = 2000
) -> str:
    """Helper function to call OpenAI API."""
    response = openai.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a helpful assistant that analyzes action sequences and outputs valid JSON."},
            {"role": "user", "content": prompt}
        ],
        max_completion_tokens=max_completion_tokens,
    )
    
    response_text = response.choices[0].message.content.strip()
    
    # Remove markdown code blocks if present
    if response_text.startswith("```"):
        lines = response_text.split("\n")
        response_text = "\n".join(lines[1:-1]) if len(lines) > 2 else response_text
        if response_text.startswith("json"):
            response_text = response_text[4:].strip()
    
    return response_text


def filter_substeps_by_time(
    substeps: List[Dict],
    start_time: float,
    end_time: float
) -> List[Dict]:
    """
    Filter substeps that fall within the given time segment.
    A substep is included if it overlaps with the segment.
    """
    filtered = []
    for substep in substeps:
        substep_start = substep.get("start", substep.get("start_time", 0))
        substep_stop = substep.get("stop", substep.get("end_time", 0))
        
        # Check for overlap: substep overlaps if it starts before segment ends
        # and ends after segment starts
        if substep_start < end_time and substep_stop > start_time:
            filtered.append(substep)
    
    return filtered


def predict_action_for_segment(
    segment: Dict,
    substeps: List[Dict],
    video_uid: str,
    segment_idx: int,
    model: str = "gpt-5",
    verbose: bool = True
) -> SegmentPrediction:
    """
    Predict action for a single ground truth segment.
    
    Stage 1: Filter substeps within the time segment
    Stage 2: Use COT prompting to infer action and object
    """
    start_time = time.time()
    
    gt_start = segment["start_time"]
    gt_end = segment["end_time"]
    gt_description = segment["step_description"]
    duration = gt_end - gt_start
    
    # Stage 1: Filter substeps by time
    filtered_substeps = filter_substeps_by_time(substeps, gt_start, gt_end)
    
    if verbose:
        print(f"  Segment {segment_idx}: {gt_start:.2f}s - {gt_end:.2f}s ({duration:.2f}s)")
        print(f"    GT: {gt_description}")
        print(f"    Found {len(filtered_substeps)} substeps in this segment")
    
    # Stage 2: Infer action using COT prompting
    try:
        substeps_json = json.dumps(filtered_substeps, indent=2) if filtered_substeps else "[]"
        
        allowed_verbs_str = ", ".join(sorted(step_actions))
        allowed_objects_str = ", ".join(sorted(object_bank))
        
        prompt = STAGE2_INFER_ACTION.format(
            start_time=gt_start,
            end_time=gt_end,
            duration=duration,
            substeps=substeps_json,
            substep_count=len(filtered_substeps),
            allowed_verbs=allowed_verbs_str,
            allowed_objects=allowed_objects_str,
            example=ONESHOT_EXAMPLE
        )
        
        response = call_llm(prompt, model)
        prediction_data = json.loads(response)
        
        predicted_action = prediction_data.get("predicted_action", "")
        predicted_verb = prediction_data.get("verb", "")
        predicted_object = prediction_data.get("object", "")
        reasoning = prediction_data.get("reasoning", "")
        
        # Validate two-word format
        word_count = len(predicted_action.split())
        if word_count != 2:
            error_msg = f"Warning: Predicted action '{predicted_action}' has {word_count} words (should be 2)"
            if verbose:
                print(f"    ⚠ {error_msg}")
        
        if verbose:
            print(f"    Predicted: {predicted_action} (verb: {predicted_verb}, object: {predicted_object})")
        
        stage_latency = time.time() - start_time
        
        return SegmentPrediction(
            video_uid=video_uid,
            segment_idx=segment_idx,
            gt_start=gt_start,
            gt_end=gt_end,
            gt_description=gt_description,
            predicted_action=predicted_action,
            predicted_verb=predicted_verb,
            predicted_object=predicted_object,
            reasoning=reasoning,
            num_substeps=len(filtered_substeps),
            substeps=filtered_substeps,
            stage_latency=stage_latency,
            error=""
        )
        
    except Exception as e:
        error_msg = f"Error predicting segment {segment_idx}: {str(e)}"
        if verbose:
            print(f"    ✗ {error_msg}")
        
        return SegmentPrediction(
            video_uid=video_uid,
            segment_idx=segment_idx,
            gt_start=gt_start,
            gt_end=gt_end,
            gt_description=gt_description,
            predicted_action="",
            predicted_verb="",
            predicted_object="",
            reasoning="",
            num_substeps=len(filtered_substeps),
            substeps=filtered_substeps,
            stage_latency=time.time() - start_time,
            error=error_msg
        )


def run_validation_pipeline(
    validation_data: Dict,
    substeps_dict: Dict[str, List[Dict]],
    model: str = "gpt-5",
    verbose: bool = True,
    max_videos: int = None
) -> ValidationResult:
    """
    Run validation pipeline on all videos and segments.
    
    Args:
        validation_data: Dict with 'videos' list from goalstep_val_cooking_reduced_descriptions.json
        substeps_dict: Dict mapping video_uid to list of detected substeps/actions
        model: OpenAI model to use
        verbose: Print progress
        max_videos: Maximum number of videos to process (None for all)
    
    Returns:
        ValidationResult with all predictions
    """
    start_time = time.time()
    predictions = []
    errors = []
    
    videos = validation_data.get("videos", [])
    if max_videos:
        videos = videos[:max_videos]
    
    total_segments = sum(len(video.get("segments", [])) for video in videos)
    
    if verbose:
        print(f"Processing {len(videos)} videos with {total_segments} segments total")
        print("="*100)
    
    for video_idx, video in enumerate(videos, 1):
        video_uid = video["video_uid"]
        segments = video.get("segments", [])
        
        if verbose:
            print(f"\nVideo {video_idx}/{len(videos)}: {video_uid}")
            print(f"  Goal: {video.get('goal_description', 'N/A')}")
            print(f"  Segments: {len(segments)}")
        
        # Get substeps for this video
        substeps = substeps_dict.get(video_uid, [])
        
        if not substeps:
            error_msg = f"No substeps found for video {video_uid}"
            errors.append(error_msg)
            if verbose:
                print(f"  ⚠ {error_msg}")
            continue
        
        if verbose:
            print(f"  Total detected substeps: {len(substeps)}")
        
        # Process each segment
        for seg_idx, segment in enumerate(segments):
            prediction = predict_action_for_segment(
                segment=segment,
                substeps=substeps,
                video_uid=video_uid,
                segment_idx=seg_idx,
                model=model,
                verbose=verbose
            )
            predictions.append(prediction)
            
            if prediction.error:
                errors.append(prediction.error)
    
    total_latency = time.time() - start_time
    avg_latency = total_latency / len(predictions) if predictions else 0
    
    if verbose:
        print("\n" + "="*100)
        print(f"✓ Completed {len(predictions)} predictions in {total_latency:.2f}s")
        print(f"  Average latency per segment: {avg_latency:.2f}s")
        if errors:
            print(f"  Errors: {len(errors)}")
    
    return ValidationResult(
        predictions=predictions,
        total_segments=len(predictions),
        total_latency=total_latency,
        avg_latency_per_segment=avg_latency,
        errors=errors
    )


def save_validation_results(result: ValidationResult, output_file: str):
    """Save validation results to JSON file."""
    output = {
        "metadata": {
            "total_segments": result.total_segments,
            "total_latency": result.total_latency,
            "avg_latency_per_segment": result.avg_latency_per_segment,
            "num_errors": len(result.errors),
            "errors": result.errors
        },
        "predictions": []
    }
    
    for pred in result.predictions:
        output["predictions"].append({
            "video_uid": pred.video_uid,
            "segment_idx": pred.segment_idx,
            "ground_truth": {
                "start_time": pred.gt_start,
                "end_time": pred.gt_end,
                "description": pred.gt_description
            },
            "prediction": {
                "action": pred.predicted_action,
                "verb": pred.predicted_verb,
                "object": pred.predicted_object,
                "reasoning": pred.reasoning
            },
            "substeps": {
                "count": pred.num_substeps,
                "actions": pred.substeps
            },
            "latency": pred.stage_latency,
            "error": pred.error
        })
    
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\n✓ Results saved to {output_file}")


def load_substeps_from_pipeline_outputs(
    pipeline_outputs_dir: str = "pipeline_outputs"
) -> Dict[str, List[Dict]]:
    """
    Load detected substeps/actions for all videos from pipeline_outputs directory.
    
    Returns:
        Dict mapping video_uid to list of detected actions
    """
    substeps_dict = {}
    pipeline_path = Path(pipeline_outputs_dir)
    
    if not pipeline_path.exists():
        print(f"Warning: {pipeline_outputs_dir} directory not found")
        return substeps_dict
    
    # Iterate through video directories
    for video_dir in pipeline_path.iterdir():
        if not video_dir.is_dir():
            continue
        
        video_uid = video_dir.name
        detections_file = video_dir / "detections" / f"{video_uid}_actions.json"
        
        if detections_file.exists():
            try:
                with open(detections_file, 'r') as f:
                    actions = json.load(f)
                    substeps_dict[video_uid] = actions
            except Exception as e:
                print(f"Warning: Could not load {detections_file}: {e}")
    
    return substeps_dict


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Run validation-based prompt pipeline'
    )
    parser.add_argument(
        '--validation_file',
        type=str,
        default='goalstep_val_cooking_reduced_descriptions.json',
        help='Path to validation JSON file'
    )
    parser.add_argument(
        '--pipeline_outputs_dir',
        type=str,
        default='pipeline_outputs',
        help='Directory containing detected substeps for each video'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='validation_predictions.json',
        help='Output file for predictions'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='gpt-5',
        help='OpenAI model to use'
    )
    parser.add_argument(
        '--max_videos',
        type=int,
        default=None,
        help='Maximum number of videos to process (for testing)'
    )
    
    args = parser.parse_args()
    
    # Load validation data
    print(f"Loading validation data from {args.validation_file}...")
    with open(args.validation_file, 'r') as f:
        validation_data = json.load(f)
    
    print(f"✓ Loaded validation data")
    
    # Load substeps from pipeline outputs
    print(f"\nLoading substeps from {args.pipeline_outputs_dir}...")
    substeps_dict = load_substeps_from_pipeline_outputs(args.pipeline_outputs_dir)
    print(f"✓ Loaded substeps for {len(substeps_dict)} videos")
    
    if not substeps_dict:
        print("✗ No substeps found. Make sure pipeline_outputs directory contains video detections.")
        sys.exit(1)
    
    # Run validation pipeline
    result = run_validation_pipeline(
        validation_data=validation_data,
        substeps_dict=substeps_dict,
        model=args.model,
        verbose=True,
        max_videos=args.max_videos
    )
    
    # Save results
    save_validation_results(result, args.output)
    
    # Print summary
    print("\n" + "="*100)
    print("SUMMARY")
    print("="*100)
    print(f"Total segments processed: {result.total_segments}")
    print(f"Total time: {result.total_latency:.2f}s")
    print(f"Average time per segment: {result.avg_latency_per_segment:.2f}s")
    if result.errors:
        print(f"\nErrors encountered: {len(result.errors)}")
        for error in result.errors[:5]:  # Show first 5 errors
            print(f"  - {error}")
        if len(result.errors) > 5:
            print(f"  ... and {len(result.errors) - 5} more")
    print("\n✓ Validation pipeline completed!")
