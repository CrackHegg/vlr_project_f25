"""
Single-Pass Prompt for Action Aggregation
Uses one LLM call to aggregate substeps into high-level actions.
"""

import json
import sys
import time
from typing import List, Dict, Any
from dataclasses import dataclass
import openai
from dotenv import load_dotenv
import os

load_dotenv()

# Allowed verbs for step-level actions
step_actions = ['mix', 'setup', 'roast', 'stir', 'dispose', 'clear', 'slice', 'heat', 'fry', 'cut', 
                'arrange', 'declutter', 'flip', 'add', 'simmer', 'dice', 'trash', 'divide', 'remove', 
                'garnish', 'saute', 'fold', 'blend', 'shape', 'scoop', 'chop', 'make', 'season', 'clean',
                'cook', 'check', 'wash', 'measure', 'boil', 'set_up', 'flatten', 'lay', 'sort', 'toast', 
                'reduce', 'regulate', 'stir_fry', 'peel', 'roll', 'pound', 'prepare', 'serve', 'bake', 'put', 'wrap']

# Allowed objects for step-level actions
object_bank = [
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


SINGLE_PASS_PROMPT = """You are analyzing a sequence of low-level actions (substeps) and need to aggregate them into high-level cooking steps.

EXAMPLE INPUT (substeps):
[
  {"action": "take scallops", "start": 8.69, "stop": 10.5},
  {"action": "put scallops in pan", "start": 10.5, "stop": 12.3},
  {"action": "stir scallops", "start": 12.3, "stop": 52.54},
  {"action": "turn knob", "start": 52.87, "stop": 54.2},
  {"action": "adjust heat", "start": 54.2, "stop": 56.26},
  {"action": "stir scallops", "start": 56.66, "stop": 67.25},
  {"action": "taste pasta", "start": 144.63, "stop": 148.51},
  {"action": "stir pasta", "start": 148.68, "stop": 159.94}
]

EXAMPLE OUTPUT (high-level steps with substeps):
[
  {
    "action": "stir_fry scallops",
    "verb": "stir_fry",
    "start": 8.69,
    "stop": 67.25,
    "substeps": [
      {"action": "take scallops", "start": 8.69, "stop": 10.5},
      {"action": "put scallops in pan", "start": 10.5, "stop": 12.3},
      {"action": "stir scallops", "start": 12.3, "stop": 52.54},
      {"action": "turn knob", "start": 52.87, "stop": 54.2},
      {"action": "adjust heat", "start": 54.2, "stop": 56.26},
      {"action": "stir scallops", "start": 56.66, "stop": 67.25}
    ]
  },
  {
    "action": "check pasta",
    "verb": "check",
    "start": 144.63,
    "stop": 159.94,
    "substeps": [
      {"action": "taste pasta", "start": 144.63, "stop": 148.51},
      {"action": "stir pasta", "start": 148.68, "stop": 159.94}
    ]
  }
]

CRITICAL REQUIREMENTS:
- High-level actions MUST be exactly TWO WORDS: "<verb> <noun>" (e.g., "stir_fry scallops", "check pasta")
- First word: verb from the ALLOWED VERBS list below
- Second word: object/noun from the ALLOWED OBJECTS list below
- Group semantically related substeps together
- Start/stop times span all substeps in the group
- Aim for {suggested_steps} high-level steps based on video duration
- Maximum 20 high-level steps total
- Substeps maintain their original action descriptions and timestamps
- Output ONLY valid JSON - no explanations, no markdown, no extra text

ALLOWED VERBS (you MUST use only these):
{allowed_verbs}

ALLOWED OBJECTS (you MUST use only these):
{allowed_objects}

INPUT SUBSTEPS (total: {substep_count}, video duration: {video_duration:.1f}s):
{substeps}

Analyze the temporal and semantic patterns, then group substeps into ~{suggested_steps} high-level actions.
Consider natural breakpoints where activity changes and typical cooking workflows.

Output format - a JSON array of objects:
[
  {{
    "action": "verb object",
    "verb": "verb",
    "start": 0.0,
    "stop": 10.0,
    "substeps": [
      {{"action": "substep text", "start": 0.0, "stop": 2.0}},
      {{"action": "substep text", "start": 2.0, "stop": 5.0}}
    ]
  }}
]

Output (JSON only):"""


@dataclass
class SinglePassResult:
    """Result from single-pass aggregation."""
    final_actions: List[Dict]
    latency: float
    errors: List[str]


def call_llm(
    prompt: str,
    model: str = "gpt-4o",
    max_completion_tokens: int = 50000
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
    
    # Remove any trailing text after the JSON
    last_bracket = max(response_text.rfind(']'), response_text.rfind('}'))
    if last_bracket != -1:
        response_text = response_text[:last_bracket + 1]
    
    return response_text


def run_single_pass(
    substeps: List[Dict[str, Any]],
    model: str = "gpt-4o",
    verbose: bool = True
) -> SinglePassResult:
    """
    Run single-pass aggregation.
    
    Args:
        substeps: List of substep dictionaries with 'action', 'start', 'stop'
        model: OpenAI model to use
        verbose: Print progress messages
    
    Returns:
        SinglePassResult with final actions and metadata
    """
    start_time = time.time()
    errors = []
    
    # Calculate video duration and suggested steps
    if substeps:
        video_duration = max(s['stop'] for s in substeps)
        # Use data-driven approach: 0.55 steps per minute from training data
        suggested_steps = max(1, min(20, int((video_duration / 60.0) * 0.55)))
    else:
        video_duration = 0
        suggested_steps = 1
    
    if verbose:
        print(f"Processing {len(substeps)} substeps...")
        print(f"Video duration: {video_duration:.1f}s ({video_duration/60:.1f} min)")
        print(f"Suggested high-level steps: {suggested_steps}")
    
    substeps_json = json.dumps(substeps, indent=2)
    
    # Format allowed lists
    allowed_verbs_str = ", ".join(sorted(step_actions))
    allowed_objects_str = ", ".join(sorted(object_bank))
    
    # Create single prompt
    prompt = SINGLE_PASS_PROMPT.format(
        substeps=substeps_json,
        substep_count=len(substeps),
        video_duration=video_duration,
        suggested_steps=suggested_steps,
        allowed_verbs=allowed_verbs_str,
        allowed_objects=allowed_objects_str
    )
    
    if verbose:
        print(f"\nCalling LLM ({model})...")
    
    try:
        response = call_llm(prompt, model)
        
        # Try to parse JSON
        try:
            final_actions = json.loads(response)
        except json.JSONDecodeError as json_err:
            if verbose:
                print(f"  ⚠ JSON parse error: {json_err.msg}")
                print(f"  → Attempting to repair JSON...")
            
            # Clean up response
            cleaned = response.strip()
            if cleaned.startswith('```'):
                lines = cleaned.split('\n')
                cleaned = '\n'.join(lines[1:-1]) if len(lines) > 2 else cleaned
            
            # Try to find valid JSON array
            start_idx = cleaned.find('[')
            if start_idx != -1:
                # Find matching closing bracket
                bracket_count = 0
                end_idx = -1
                for i in range(start_idx, len(cleaned)):
                    if cleaned[i] == '[':
                        bracket_count += 1
                    elif cleaned[i] == ']':
                        bracket_count -= 1
                        if bracket_count == 0:
                            end_idx = i + 1
                            break
                
                if end_idx != -1:
                    repaired = cleaned[start_idx:end_idx]
                else:
                    # Find last complete object
                    last_complete = cleaned.rfind('}')
                    repaired = cleaned[start_idx:last_complete+1] + ']' if last_complete != -1 else cleaned[start_idx:]
                
                # Fix common JSON errors
                repaired = repaired.replace("'", '"')
                repaired = repaired.replace(',]', ']')
                repaired = repaired.replace(',}', '}')
                
                try:
                    final_actions = json.loads(repaired)
                    if verbose:
                        print(f"  ✓ Successfully repaired JSON")
                except json.JSONDecodeError:
                    # Extract complete objects one by one
                    objects = []
                    depth = 0
                    obj_start = -1
                    in_string = False
                    escape_next = False
                    
                    for i, char in enumerate(repaired):
                        if escape_next:
                            escape_next = False
                            continue
                        if char == '\\' and in_string:
                            escape_next = True
                            continue
                        if char == '"' and not in_string:
                            in_string = True
                        elif char == '"' and in_string:
                            in_string = False
                        elif not in_string:
                            if char == '{':
                                if depth == 0:
                                    obj_start = i
                                depth += 1
                            elif char == '}':
                                depth -= 1
                                if depth == 0 and obj_start != -1:
                                    try:
                                        obj = json.loads(repaired[obj_start:i+1])
                                        objects.append(obj)
                                        obj_start = -1
                                    except:
                                        pass
                    
                    if objects:
                        final_actions = objects
                        if verbose:
                            print(f"  ✓ Salvaged {len(objects)} complete objects")
                    else:
                        raise json_err
            else:
                raise json_err
        
        # Validate actions
        if not isinstance(final_actions, list):
            final_actions = []
            errors.append("Response was not a list")
        
        # Validate that all actions have exactly two words
        for action in final_actions:
            action_text = action.get("action", "")
            word_count = len(action_text.split())
            if word_count != 2:
                warning_msg = f"Action '{action_text}' has {word_count} words (should be 2)"
                errors.append(warning_msg)
                if verbose:
                    print(f"  ⚠ {warning_msg}")
        
        latency = time.time() - start_time
        
        if verbose:
            print(f"\n✓ Completed in {latency:.2f}s")
            print(f"  Generated {len(final_actions)} high-level actions")
            for i, action in enumerate(final_actions, 1):
                duration = action['stop'] - action['start']
                num_substeps = len(action.get('substeps', []))
                print(f"  {i}. {action['action']} ({action['verb']}) - {duration:.1f}s, {num_substeps} substeps")
        
        return SinglePassResult(
            final_actions=final_actions,
            latency=latency,
            errors=errors
        )
        
    except Exception as e:
        errors.append(f"LLM call failed: {str(e)}")
        if verbose:
            print(f"  ✗ Error: {str(e)}")
        
        return SinglePassResult(
            final_actions=[],
            latency=time.time() - start_time,
            errors=errors
        )


def save_results(result: SinglePassResult, output_file: str = "single_pass_results.json"):
    """Save results to JSON file."""
    output = {
        "latency": result.latency,
        "errors": result.errors,
        "final_actions": result.final_actions,
        "num_actions": len(result.final_actions)
    }
    
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\n✓ Results saved to {output_file}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Run single-pass aggregation on substeps'
    )
    parser.add_argument(
        '--substeps_file',
        '--json_file',
        type=str,
        required=True,
        dest='substeps_file',
        help='Path to substeps/actions JSON file'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output file for results (default: auto-generated)'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='gpt-4o',
        help='OpenAI model to use'
    )
    
    args = parser.parse_args()
    
    # Load substeps
    print(f"Loading substeps from {args.substeps_file}...")
    with open(args.substeps_file, 'r') as f:
        data = json.load(f)
    
    # Extract substeps (handles multiple formats)
    if 'action_pairs' in data:
        test_substeps = data['action_pairs']
    elif 'substeps' in data:
        test_substeps = data['substeps']
    elif isinstance(data, list):
        test_substeps = data
    else:
        print(f"✗ Error: Could not find substeps/action_pairs in input file")
        sys.exit(1)
    
    # Set default output path if not specified
    if args.output is None:
        from pathlib import Path
        input_path = Path(args.substeps_file)
        output_name = input_path.stem.replace('_substeps', '').replace('_action_pairs', '') + '_single_pass_output.json'
        args.output = str(input_path.with_name(output_name))
    
    print(f"✓ Loaded {len(test_substeps)} substeps/action pairs")
    
    # Run single-pass aggregation
    result = run_single_pass(test_substeps, model=args.model, verbose=True)
    
    # Display results
    print("\n" + "="*100)
    print("RESULTS")
    print("="*100)
    
    if result.errors:
        print("\n⚠ Errors:")
        for error in result.errors:
            print(f"  - {error}")
    
    print(f"\nFinal Actions ({len(result.final_actions)}):")
    for i, action in enumerate(result.final_actions, 1):
        duration = action['stop'] - action['start']
        num_substeps = len(action.get('substeps', []))
        print(f"\n{i}. {action['action']} ({action['verb']})")
        print(f"   Time: {action['start']:.2f}s - {action['stop']:.2f}s (duration: {duration:.2f}s)")
        print(f"   Substeps ({num_substeps}):")
        for j, substep in enumerate(action.get('substeps', []), 1):
            print(f"      {j}. {substep['action']} [{substep['start']:.2f}s - {substep['stop']:.2f}s]")
    
    print("\n" + "="*100)
    
    # Save results
    save_results(result, args.output)
