"""
Multi-Stage Prompt Pipeline for Action Aggregation
Breaks down action aggregation into explicit reasoning steps.
"""

import json
import sys
import time
from typing import List, Dict, Tuple, Any
from dataclasses import dataclass
import openai
from dotenv import load_dotenv
import os
# from new_videos import step_actions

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

# One-shot example for demonstration
ONESHOT_EXAMPLE = """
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
- High-level actions MUST be exactly TWO WORDS: one verb + one noun (e.g., "stir_fry scallops", "check pasta")
- Format: "<verb> <noun>" where verb is from the allowed actions list
- Examples of correct format: "cook pasta", "wash utensils", "prepare ingredients", "clean dishes"
- NEVER use more than two words (e.g., NOT "prepare utensils and ingredients" or "clean all the utensils")
- Verbs must match the allowed actions list
- Start/stop times span all substeps in the group
- Substeps maintain their original action descriptions
---
"""


# Stage 1: Determine number of high-level steps
STAGE1_DETERMINE_STEPS = """You are analyzing a sequence of low-level actions (substeps) to determine how many high-level steps/actions are present.

{example}

Your task: Analyze the temporal and semantic patterns in the substeps to determine how many distinct high-level actions should be identified.

Consider:
- Natural breakpoints where the type of activity changes
- Semantic shifts in what is being accomplished
- Typical duration of meaningful actions (avoid too granular or too broad)
- Activities that logically group together
- IMPORTANT: Maximum limit is 20 high-level actions
- The example shows 2 actions for a short sequence - scale proportionally for longer sequences
- For large sequences (100+ substeps), you should use MORE steps to ensure good coverage
- Aim for ~10-50 substeps per high-level action as a rough guideline
- Be specific like in the example (e.g., "stir_fry scallops" not just "cook")

Input substeps (total count: {substep_count}):
{substeps}

Think about the transitions and groupings, then output ONLY a JSON object with this format:
{{"num_steps": <integer>, "reasoning": "<brief explanation of why this number>"}}

Note: num_steps should be between 1 and 20. For {substep_count} substeps, consider using {suggested_steps} to ensure all substeps are covered.

Output:"""


# Stage 2: Assign substeps to ONE step (called multiple times)
STAGE2_ASSIGN_SUBSTEPS_SINGLE = """You are assigning substeps to high-level step {step_id} out of {num_steps} total steps.

{example}

Previous assignments (already claimed substeps):
{previous_assignments}

Available substeps (all substeps with their indices):
{substeps}

Your task: Select which substep indices belong to step {step_id}.

Guidelines:
- Use 0-based indexing for substeps
- This is step {step_id} of {num_steps}, so focus on substeps in the temporal range: roughly from index {expected_start_idx} to {expected_end_idx}
- Substeps can be shared with adjacent steps if they represent transitions
- Group semantically related actions together
- Try to include at least {min_substeps} substeps unless there's a good reason not to
- Avoid leaving gaps - every substep should eventually be assigned to some step

Output ONLY a JSON object with this format:
{{
  "step_id": {step_id},
  "substep_indices": [list of indices],
  "reasoning": "brief explanation of why these substeps belong together"
}}

Output:"""


# Stage 3: Infer action labels for each step
STAGE3_INFER_ACTIONS = """You have grouped substeps into {num_steps} high-level steps. Now determine the action label and verb for each step based on its substeps.

{example}

Step assignments:
{assignments}

Full substep details:
{substeps}

ALLOWED STEP ACTIONS (you MUST use only these verbs for your step actions):
{allowed_actions}

ALLOWED OBJECTS (you MUST use only these objects/nouns for your step actions):
{allowed_objects}

Your task: For each step group, analyze the substeps it contains and infer:
1. A descriptive action label that is EXACTLY TWO WORDS: one verb + one noun (e.g., "stir_fry scallops", "check pasta", "add spinach")
2. An appropriate verb from the ALLOWED STEP ACTIONS list above (e.g., "stir_fry", "check", "add")
3. An appropriate object/noun from the ALLOWED OBJECTS list above (e.g., "scallops", "pasta", "spinach")

CRITICAL REQUIREMENTS:
- Action labels MUST be EXACTLY TWO WORDS in the format: "<verb> <noun>"
- First word: verb from the ALLOWED STEP ACTIONS list
- Second word: a specific noun from the ALLOWED OBJECTS list
- Examples: "cook rice", "wash dishes", "prepare vegetables", "clean counter"
- NEVER use more than two words (e.g., NOT "prepare utensils and ingredients")
- NEVER use nouns not in the ALLOWED OBJECTS list
- The verb MUST be chosen from the allowed actions list provided above
- The noun MUST be chosen from the allowed objects list provided above
- If the exact verb/noun isn't in the list, choose the closest related one
- Consider the PRIMARY goal of the substeps in each group
- Use standard cooking terminology (like the example)
- Look at what ingredients/items are being manipulated in the substeps

Output ONLY a JSON object with this format:
{{
  "inferred_actions": [
    {{"step_id": 0, "action": "specific action with object", "verb": "verb", "reasoning": "why this label"}},
    {{"step_id": 1, "action": "action description", "verb": "verb", "reasoning": "why this label"}},
    ...
  ]
}}

Output:"""


# Stage 4: Combine into final output
STAGE4_COMBINE = """You have completed the analysis. Now combine all information into the final output format with hierarchical structure.

{example}

Number of steps: {num_steps}

Step assignments:
{assignments}

Inferred actions:
{inferred_actions}

Full substep details:
{substeps}

Your task: Create the final hierarchical output where each high-level action contains its associated substeps.

Rules:
- CRITICAL: Each action field MUST be exactly TWO WORDS: "<verb> <noun>" (e.g., "stir_fry scallops", "check pasta")
- Start time = earliest start time of any substep in the group
- Stop time = latest stop time of any substep in the group
- Use the action labels from stage 3 exactly as provided (should already be two words)
- Use the verb as-is from stage 3 (don't modify it)
- Include the full substep information (action, start, stop) for each substep assigned to this step
- Substeps should maintain their original order by their indices
- Ensure all timestamps are numbers (not strings)
- CRITICAL: Output ONLY valid JSON - no explanations, no markdown code blocks, no text before or after
- DO NOT use single quotes - use double quotes for all strings
- DO NOT add trailing commas after the last element in arrays or objects
- Ensure all JSON strings are properly escaped

Output format - a JSON array of objects (like the example above):
[
  {{
    "action": "specific action description with object",
    "verb": "verb from stage 3",
    "start": 0.0,
    "stop": 10.0,
    "substeps": [
      {{"action": "substep action text", "start": 0.0, "stop": 2.0}},
      {{"action": "substep action text", "start": 2.0, "stop": 5.0}}
    ]
  }},
  {{
    "action": "specific action description with object",
    "verb": "verb from stage 3",
    "start": 8.0,
    "stop": 20.0,
    "substeps": [
      {{"action": "substep action", "start": 8.0, "stop": 12.0}},
      ...
    ]
  }}
]

Output (JSON only):"""


@dataclass
class PipelineResult:
    """Result from the full pipeline execution."""
    stage1_num_steps: int
    stage1_reasoning: str
    stage2_assignments: List[Dict]
    stage3_inferred_actions: List[Dict]
    final_actions: List[Dict]  # Changed to Dict to include substeps
    total_latency: float
    stage_latencies: Dict[str, float]
    errors: List[str]


def call_llm(
    prompt: str,
    model: str = "gpt-5",
    max_completion_tokens: int = 10000
) -> str:
    """Helper function to call OpenAI API."""
    response = openai.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a helpful assistant that analyzes action sequences and outputs a valid JSON."},
            {"role": "user", "content": prompt}
        ],
        max_completion_tokens = max_completion_tokens,
    )
    
    response_text = response.choices[0].message.content.strip()
    
    # Remove markdown code blocks if present
    if response_text.startswith("```"):
        lines = response_text.split("\n")
        response_text = "\n".join(lines[1:-1]) if len(lines) > 2 else response_text
        if response_text.startswith("json"):
            response_text = response_text[4:].strip()
    
    # Remove any trailing text after the JSON
    # Find the last ] or } that closes the JSON
    last_bracket = max(response_text.rfind(']'), response_text.rfind('}'))
    if last_bracket != -1:
        response_text = response_text[:last_bracket + 1]
    
    return response_text


def run_pipeline(
    substeps: List[Dict[str, Any]],
    model: str = "gpt-5",
    verbose: bool = True
) -> PipelineResult:
    """
    Run the full 4-stage pipeline.
    
    Args:
        substeps: List of substep dictionaries with 'action', 'start', 'stop'
        model: OpenAI model to use
        temperature: Sampling temperature
        verbose: Print progress messages
    
    Returns:
        PipelineResult with all intermediate and final outputs
    """
    start_time = time.time()
    stage_latencies = {}
    errors = []
    
    substeps_json = json.dumps(substeps, indent=2)
    
    # Stage 1: Determine number of steps
    if verbose:
        print("Stage 1: Determining number of high-level steps...")
    
    stage_start = time.time()
    try:
        # Warn if too many substeps
        if len(substeps) > 100 and verbose:
            print(f"  ⚠ Warning: {len(substeps)} substeps is very large. Consider filtering/sampling first.")
            print(f"  ⚠ Pipeline may not cover all substeps or may produce errors.")
        
        # Calculate suggested number of steps based on substep count
        # Aim for ~20-30 substeps per high-level action
        suggested_steps = min(20, max(5, len(substeps) // 8))
        
        prompt1 = STAGE1_DETERMINE_STEPS.format(
            substeps=substeps_json,
            example=ONESHOT_EXAMPLE,
            substep_count=len(substeps),
            suggested_steps=suggested_steps
        )
        response1 = call_llm(prompt1, model,max_completion_tokens=10000)
        stage1_data = json.loads(response1)
        num_steps = stage1_data["num_steps"]
        
        # Enforce maximum of 20 steps
        if num_steps > 20:
            if verbose:
                print(f"  ⚠ Capping {num_steps} steps to maximum of 20")
            num_steps = 20
        
        stage1_reasoning = stage1_data.get("reasoning", "")
        stage_latencies["stage1"] = time.time() - stage_start
        
        if verbose:
            print(f"  → Identified {num_steps} high-level steps")
            print(f"  → Reasoning: {stage1_reasoning}")
    except Exception as e:
        errors.append(f"Stage 1 error: {str(e)}")
        return PipelineResult(
            stage1_num_steps=0,
            stage1_reasoning="",
            stage2_assignments=[],
            stage3_inferred_actions=[],
            final_actions=[],
            total_latency=time.time() - start_time,
            stage_latencies=stage_latencies,
            errors=errors
        )
    
    # Stage 2: Assign substeps to steps (one step at a time)
    if verbose:
        print("\nStage 2: Assigning substeps to each step (sequential)...")
    
    stage_start = time.time()
    assignments = []
    try:
        # Calculate expected range for each step
        substeps_per_step = len(substeps) / num_steps
        
        for step_id in range(num_steps):
            if verbose:
                print(f"  Assigning substeps for step {step_id}...")
            
            # Expected range for this step
            expected_start = int(step_id * substeps_per_step)
            expected_end = int((step_id + 1) * substeps_per_step)
            min_substeps = max(1, int(substeps_per_step * 0.5))  # At least half the average
            
            # Format previous assignments
            prev_assignments_str = json.dumps(assignments, indent=2) if assignments else "None yet"
            
            prompt2 = STAGE2_ASSIGN_SUBSTEPS_SINGLE.format(
                step_id=step_id,
                num_steps=num_steps,
                substeps=substeps_json,
                example=ONESHOT_EXAMPLE,
                previous_assignments=prev_assignments_str,
                expected_start_idx=expected_start,
                expected_end_idx=expected_end,
                min_substeps=min_substeps
            )
            
            response2 = call_llm(prompt2, model, max_completion_tokens=10000)
            assignment = json.loads(response2)
            assignments.append(assignment)
            
            if verbose:
                print(f"    → Assigned {len(assignment['substep_indices'])} substeps")
        
        # Validate that we got the expected number of assignments
        if len(assignments) != num_steps:
            if verbose:
                print(f"  ⚠ Expected {num_steps} assignments, got {len(assignments)}")
        
        # Check coverage of substeps
        assigned_indices = set()
        for assign in assignments:
            assigned_indices.update(assign['substep_indices'])
        if len(assigned_indices) < len(substeps):
            if verbose:
                print(f"  ⚠ Only {len(assigned_indices)}/{len(substeps)} substeps were assigned")
                print(f"  ⚠ Missing substeps: {len(substeps) - len(assigned_indices)}")
                missing = set(range(len(substeps))) - assigned_indices
                print(f"  ⚠ Missing indices: {sorted(missing)}")
        
        stage_latencies["stage2"] = time.time() - stage_start
        
        if verbose:
            print(f"  → Created {len(assignments)} step assignments")
            for assign in assignments:
                print(f"     Step {assign['step_id']}: {len(assign['substep_indices'])} substeps")
    except Exception as e:
        errors.append(f"Stage 2 error: {str(e)}")
        return PipelineResult(
            stage1_num_steps=num_steps,
            stage1_reasoning=stage1_reasoning,
            stage2_assignments=[],
            stage3_inferred_actions=[],
            final_actions=[],
            total_latency=time.time() - start_time,
            stage_latencies=stage_latencies,
            errors=errors
        )
    
    # Stage 3: Infer action labels
    if verbose:
        print("\nStage 3: Inferring action labels for each step...")
    
    stage_start = time.time()
    try:
        # Format the allowed actions as a readable list
        allowed_actions_str = ", ".join(sorted(step_actions))
        allowed_objects_str = ", ".join(sorted(object_bank))
        
        prompt3 = STAGE3_INFER_ACTIONS.format(
            num_steps=num_steps,
            assignments=json.dumps(assignments, indent=2),
            substeps=substeps_json,
            allowed_actions=allowed_actions_str,
            allowed_objects=allowed_objects_str,
            example=ONESHOT_EXAMPLE
        )
        response3 = call_llm(prompt3, model)
        stage3_data = json.loads(response3)
        inferred_actions = stage3_data.get("inferred_actions", [])
        
        # Validate that all actions have exactly two words
        for action in inferred_actions:
            action_text = action.get("action", "")
            word_count = len(action_text.split())
            if word_count != 2:
                warning_msg = f"Warning: Action '{action_text}' has {word_count} words (should be exactly 2: verb + noun)"
                errors.append(warning_msg)
                if verbose:
                    print(f"  ⚠ {warning_msg}")
        
        stage_latencies["stage3"] = time.time() - stage_start
        
        if verbose:
            print(f"  → Inferred labels for {len(inferred_actions)} actions")
            for action in inferred_actions:
                print(f"     Step {action['step_id']}: {action['action']} ({action['verb']})")
    except Exception as e:
        errors.append(f"Stage 3 error: {str(e)}")
        return PipelineResult(
            stage1_num_steps=num_steps,
            stage1_reasoning=stage1_reasoning,
            stage2_assignments=assignments,
            stage3_inferred_actions=[],
            final_actions=[],
            total_latency=time.time() - start_time,
            stage_latencies=stage_latencies,
            errors=errors
        )
    
    # Stage 4: Combine into final output
    if verbose:
        print("\nStage 4: Combining into final output with timestamps...")
    
    stage_start = time.time()
    try:
        prompt4 = STAGE4_COMBINE.format(
            num_steps=num_steps,
            assignments=json.dumps(assignments, indent=2),
            inferred_actions=json.dumps(inferred_actions, indent=2),
            substeps=substeps_json,
            example=ONESHOT_EXAMPLE
        )
        response4 = call_llm(prompt4, model, max_completion_tokens=50000)
        
        # Debug: Save raw response if verbose
        if verbose:
            print(f"  → Raw response length: {len(response4)} characters")
        
        # Try to parse JSON
        try:
            final_actions_list = json.loads(response4)
        except json.JSONDecodeError as json_err:
            # If JSON parsing fails, try to salvage it
            if verbose:
                print(f"  ⚠ JSON parse error at char {json_err.pos}: {json_err.msg}")
                print(f"  → Attempting to repair JSON...")
            
            # Clean up response - remove markdown code blocks if present
            cleaned = response4.strip()
            if cleaned.startswith('```'):
                # Remove code block markers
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
                
                if end_idx == -1:
                    # Array is incomplete, try to find last complete object
                    if verbose:
                        print(f"  ⚠ Incomplete JSON array, attempting to salvage complete objects...")
                    # Find the last complete closing brace
                    last_complete = cleaned.rfind('}')
                    if last_complete != -1:
                        # Try closing the array after the last complete object
                        repaired = cleaned[start_idx:last_complete+1] + ']'
                    else:
                        repaired = cleaned[start_idx:]
                else:
                    repaired = cleaned[start_idx:end_idx]
                
                # Try to fix common JSON errors
                repaired = repaired.replace("'", '"')  # Replace single quotes with double quotes
                repaired = repaired.replace(',]', ']')  # Remove trailing commas before ]
                repaired = repaired.replace(',}', '}')  # Remove trailing commas before }
                repaired = repaired.replace(',\n]', ']')  # Remove trailing commas before ] with newline
                repaired = repaired.replace(',\n}', '}')  # Remove trailing commas before } with newline
                
                try:
                    final_actions_list = json.loads(repaired)
                    if verbose:
                        print(f"  ✓ Successfully repaired JSON (salvaged {len(final_actions_list)} actions)")
                except json.JSONDecodeError as repair_err:
                    # Last resort: try to extract individual complete objects
                    if verbose:
                        print(f"  ⚠ Still failed at pos {repair_err.pos}, attempting object-by-object extraction...")
                    
                    # Try to extract complete objects one by one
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
                        final_actions_list = objects
                        if verbose:
                            print(f"  ✓ Salvaged {len(objects)} complete objects from malformed JSON")
                    else:
                        if verbose:
                            print(f"  ✗ Failed to repair JSON. Problematic section:")
                            print(f"  {repaired[max(0, repair_err.pos-50):repair_err.pos+50]}")
                        raise json_err
            else:
                raise json_err
        
        stage_latencies["stage4"] = time.time() - stage_start
        
        # Keep as list of dicts with substeps
        final_actions = final_actions_list if isinstance(final_actions_list, list) else []
        
        # Validate that all final actions have exactly two words
        for i, action in enumerate(final_actions):
            action_text = action.get("action", "")
            word_count = len(action_text.split())
            if word_count != 2:
                warning_msg = f"Final action {i} '{action_text}' has {word_count} words (should be exactly 2: verb + noun)"
                errors.append(warning_msg)
                if verbose:
                    print(f"  ⚠ {warning_msg}")
        
        if verbose:
            print(f"  → Generated {len(final_actions)} final actions with substeps")
    except Exception as e:
        errors.append(f"Stage 4 error: {str(e)}")
        if verbose:
            print(f"  ✗ Stage 4 failed: {str(e)}")
        return PipelineResult(
            stage1_num_steps=num_steps,
            stage1_reasoning=stage1_reasoning,
            stage2_assignments=assignments,
            stage3_inferred_actions=inferred_actions,
            final_actions=[],
            total_latency=time.time() - start_time,
            stage_latencies=stage_latencies,
            errors=errors
        )
    
    total_latency = time.time() - start_time
    
    if verbose:
        print(f"\n✓ Pipeline completed in {total_latency:.2f}s")
    
    return PipelineResult(
        stage1_num_steps=num_steps,
        stage1_reasoning=stage1_reasoning,
        stage2_assignments=assignments,
        stage3_inferred_actions=inferred_actions,
        final_actions=final_actions,
        total_latency=total_latency,
        stage_latencies=stage_latencies,
        errors=errors
    )


def print_pipeline_results(result: PipelineResult):
    """Print detailed pipeline results."""
    print("\n" + "="*100)
    print("PIPELINE RESULTS")
    print("="*100)
    
    print(f"\nTotal Latency: {result.total_latency:.2f}s")
    print("\nStage Latencies:")
    for stage, latency in result.stage_latencies.items():
        print(f"  {stage}: {latency:.2f}s")
    
    if result.errors:
        print("\n⚠ Errors:")
        for error in result.errors:
            print(f"  - {error}")
    
    print("\n" + "-"*100)
    print("STAGE 1: Number of Steps")
    print("-"*100)
    print(f"Identified: {result.stage1_num_steps} steps")
    print(f"Reasoning: {result.stage1_reasoning}")
    
    print("\n" + "-"*100)
    print("STAGE 2: Substep Assignments")
    print("-"*100)
    for assign in result.stage2_assignments:
        print(f"Step {assign['step_id']}: substeps {assign['substep_indices']}")
        print(f"  Reasoning: {assign.get('reasoning', 'N/A')}")
    
    print("\n" + "-"*100)
    print("STAGE 3: Inferred Actions")
    print("-"*100)
    for action in result.stage3_inferred_actions:
        print(f"Step {action['step_id']}: {action['action']} ({action['verb']})")
        print(f"  Reasoning: {action.get('reasoning', 'N/A')}")
    
    print("\n" + "-"*100)
    print("STAGE 4: Final Actions with Timestamps (Hierarchical)")
    print("-"*100)
    for i, action_dict in enumerate(result.final_actions, 1):
        duration = action_dict["stop"] - action_dict["start"]
        print(f"{i}. {action_dict['action']} ({action_dict['verb']})")
        print(f"   Time: {action_dict['start']:.2f}s - {action_dict['stop']:.2f}s (duration: {duration:.2f}s)")
        print(f"   Substeps ({len(action_dict.get('substeps', []))}):")
        for j, substep in enumerate(action_dict.get("substeps", []), 1):
            substep_duration = substep["stop"] - substep["start"]
            print(f"      {j}. {substep['action']} [{substep['start']:.2f}s - {substep['stop']:.2f}s]")
        print()
    
    print("="*100)


def save_pipeline_results(result: PipelineResult, output_file: str = "pipeline_results.json"):
    """Save pipeline results to JSON file."""
    output = {
        "total_latency": result.total_latency,
        "stage_latencies": result.stage_latencies,
        "errors": result.errors,
        "stage1": {
            "num_steps": result.stage1_num_steps,
            "reasoning": result.stage1_reasoning
        },
        "stage2": {
            "assignments": result.stage2_assignments
        },
        "stage3": {
            "inferred_actions": result.stage3_inferred_actions
        },
        "stage4": {
            "final_actions": result.final_actions
        }
    }
    
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\n✓ Results saved to {output_file}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Run multi-stage prompt pipeline on substeps'
    )
    parser.add_argument(
        '--substeps_file',
        '--json_file',
        type=str,
        default=None,
        dest='substeps_file',
        help='Path to substeps/actions JSON file (from ActionFormer or convert_to_substeps.py)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='pipeline_results.json',
        help='Output file for pipeline results'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='gpt-5',
        help='OpenAI model to use'
    )
    
    args = parser.parse_args()
    
    # Load substeps from file if provided
    print(f"Loading substeps from {args.substeps_file}...")
    with open(args.substeps_file, 'r') as f:
        data = json.load(f)
    
    # Extract substeps (handles multiple formats)
    if 'action_pairs' in data:
        # Format from combine_verb_noun_detections.py
        test_substeps = data['action_pairs']
    elif 'substeps' in data:
        test_substeps = data['substeps']
    elif isinstance(data, list):
        test_substeps = data
    else:
        print(f"✗ Error: Could not find substeps/action_pairs in input file")
        sys.exit(1)
    
    # Set default output path based on input file if not specified
    if args.output == 'pipeline_results.json':
        from pathlib import Path
        input_path = Path(args.substeps_file)
        output_name = input_path.stem.replace('_substeps', '').replace('_action_pairs', '') + '_pipeline_output.json'
        args.output = str(input_path.with_name(output_name))
    
    print(f"✓ Loaded {len(test_substeps)} substeps/action pairs")
    
    print("\nInput substeps (first 10):")
    print(json.dumps(test_substeps[:10], indent=2))
    if len(test_substeps) > 10:
        print(f"... and {len(test_substeps) - 10} more")
    print("\n" + "="*100)
    
    # Run the pipeline
    result = run_pipeline(test_substeps, model=args.model, verbose=True)
    
    # Display detailed results
    print_pipeline_results(result)
    
    # Save results
    save_pipeline_results(result, args.output)
