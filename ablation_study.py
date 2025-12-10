"""
Ablation Study for Prompt Pipeline Variations
Tests different configurations:
1. Full: Multistep (COT) + Object Bank + Action Bank
2. Single-pass: Direct prediction without COT reasoning
3. No Object Bank: Free-form object prediction
4. No Action Bank: Free-form verb prediction
5. No Banks: Free-form verb and object prediction
"""

import json
import sys
import time
import os
from typing import List, Dict, Optional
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

# Load object bank
def load_object_bank(object_bank_file: str = "object_bank.json") -> List[str]:
    if os.path.exists(object_bank_file):
        with open(object_bank_file, 'r') as f:
            return json.load(f)
    return []

object_bank = load_object_bank()


# ============================================================================
# PROMPT TEMPLATES FOR DIFFERENT CONFIGURATIONS
# ============================================================================

# Configuration 1: Full (Multistep + Object Bank + Action Bank)
PROMPT_FULL = """You are analyzing detected substeps to predict the high-level action being performed.

EXAMPLE INPUT:
Detected substeps:
[
  {{"label": "take scallops", "start": 8.69, "stop": 10.5}},
  {{"label": "put scallops in pan", "start": 10.5, "stop": 12.3}},
  {{"label": "stir scallops", "start": 12.3, "stop": 52.54}}
]

EXAMPLE OUTPUT:
{{
  "predicted_action": "stir_fry scallops",
  "verb": "stir_fry",
  "object": "scallops",
  "reasoning": "The substeps show taking scallops, putting them in a pan, stirring them multiple times. This is clearly a stir-frying action focused on scallops."
}}

---

Detected substeps ({substep_count} substeps):
{substeps}

ALLOWED VERBS: {allowed_verbs}
ALLOWED OBJECTS: {allowed_objects}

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
- Output ONLY valid JSON - no explanations outside the JSON structure

Output format (JSON only):
{{
  "predicted_action": "<verb> <object>",
  "verb": "<verb from allowed list>",
  "object": "<object from object bank>",
  "reasoning": "<your chain-of-thought explanation>"
}}

Output:"""


# Configuration 2: Single-pass (no COT, but with banks)
PROMPT_SINGLE_PASS = """You are predicting the high-level action from detected substeps.

Detected substeps ({substep_count} substeps):
{substeps}

ALLOWED VERBS: {allowed_verbs}
ALLOWED OBJECTS: {allowed_objects}

Predict the action as "<verb> <object>" where verb is from ALLOWED VERBS and object is from ALLOWED OBJECTS.

Output format (JSON only):
{{
  "predicted_action": "<verb> <object>",
  "verb": "<verb from allowed list>",
  "object": "<object from object bank>"
}}

Output:"""


# Configuration 3: No Object Bank (COT + Action Bank only)
PROMPT_NO_OBJECT_BANK = """You are analyzing detected substeps to predict the high-level action being performed.

Detected substeps ({substep_count} substeps):
{substeps}

ALLOWED VERBS: {allowed_verbs}

Your task: Analyze the substeps and use chain-of-thought reasoning to determine:
1. What is the PRIMARY action being performed?
2. What is the MAIN object/ingredient being acted upon?
3. Which verb from the allowed list best describes this action?

Chain-of-thought reasoning guidelines:
- Look for patterns in the substeps (e.g., repeated actions, sequential operations)
- Identify the main ingredient or item being manipulated
- Consider the overall goal suggested by the sequence
- Choose the most specific verb that captures the essence of the activity
- Choose ANY appropriate object (not constrained to a list)

CRITICAL OUTPUT REQUIREMENTS:
- predicted_action MUST be EXACTLY TWO WORDS: "<verb> <object>"
- First word: verb from the ALLOWED VERBS list
- Second word: ANY appropriate object/noun
- Output ONLY valid JSON - no explanations outside the JSON structure

Output format (JSON only):
{{
  "predicted_action": "<verb> <object>",
  "verb": "<verb from allowed list>",
  "object": "<any appropriate object>",
  "reasoning": "<your chain-of-thought explanation>"
}}

Output:"""


# Configuration 4: No Action Bank (COT + Object Bank only)
PROMPT_NO_ACTION_BANK = """You are analyzing detected substeps to predict the high-level action being performed.

Detected substeps ({substep_count} substeps):
{substeps}

ALLOWED OBJECTS: {allowed_objects}

Your task: Analyze the substeps and use chain-of-thought reasoning to determine:
1. What is the PRIMARY action being performed?
2. What is the MAIN object/ingredient being acted upon?
3. Which object from the object bank best represents what's being manipulated?

Chain-of-thought reasoning guidelines:
- Look for patterns in the substeps (e.g., repeated actions, sequential operations)
- Identify the main ingredient or item being manipulated
- Consider the overall goal suggested by the sequence
- Choose ANY appropriate verb/action
- Choose the most specific object from the object bank

CRITICAL OUTPUT REQUIREMENTS:
- predicted_action MUST be EXACTLY TWO WORDS: "<verb> <object>"
- First word: ANY appropriate verb/action
- Second word: object from the ALLOWED OBJECTS list
- Output ONLY valid JSON - no explanations outside the JSON structure

Output format (JSON only):
{{
  "predicted_action": "<verb> <object>",
  "verb": "<any appropriate verb>",
  "object": "<object from object bank>",
  "reasoning": "<your chain-of-thought explanation>"
}}

Output:"""


# Configuration 5: No Banks (COT only, no constraints)
PROMPT_NO_BANKS = """You are analyzing detected substeps to predict the high-level action being performed.

Detected substeps ({substep_count} substeps):
{substeps}

Your task: Analyze the substeps and use chain-of-thought reasoning to determine:
1. What is the PRIMARY action being performed?
2. What is the MAIN object/ingredient being acted upon?

Chain-of-thought reasoning guidelines:
- Look for patterns in the substeps (e.g., repeated actions, sequential operations)
- Identify the main ingredient or item being manipulated
- Consider the overall goal suggested by the sequence
- Choose ANY appropriate verb and object

CRITICAL OUTPUT REQUIREMENTS:
- predicted_action MUST be EXACTLY TWO WORDS: "<verb> <object>"
- First word: ANY appropriate verb/action
- Second word: ANY appropriate object/noun
- Output ONLY valid JSON - no explanations outside the JSON structure

Output format (JSON only):
{{
  "predicted_action": "<verb> <object>",
  "verb": "<any appropriate verb>",
  "object": "<any appropriate object>",
  "reasoning": "<your chain-of-thought explanation>"
}}

Output:"""


@dataclass
class PredictionResult:
    """Result for a single prediction."""
    segment_id: str
    ground_truth: str
    predicted_action: str
    predicted_verb: str
    predicted_object: str
    reasoning: str
    latency: float
    error: str = ""


def call_llm(prompt: str, model: str = "gpt-4o", max_completion_tokens: int = 2000) -> str:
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


def predict_with_config(
    substeps: List[Dict],
    config_name: str,
    segment_id: str,
    ground_truth: str,
    model: str = "gpt-4o"
) -> PredictionResult:
    """Make a prediction using a specific configuration."""
    start_time = time.time()
    
    try:
        substeps_json = json.dumps(substeps, indent=2) if substeps else "[]"
        allowed_verbs_str = ", ".join(sorted(step_actions))
        allowed_objects_str = ", ".join(sorted(object_bank))
        
        # Select prompt based on configuration
        if config_name == "full":
            prompt = PROMPT_FULL.format(
                substeps=substeps_json,
                substep_count=len(substeps),
                allowed_verbs=allowed_verbs_str,
                allowed_objects=allowed_objects_str
            )
        elif config_name == "single_pass":
            prompt = PROMPT_SINGLE_PASS.format(
                substeps=substeps_json,
                substep_count=len(substeps),
                allowed_verbs=allowed_verbs_str,
                allowed_objects=allowed_objects_str
            )
        elif config_name == "no_object_bank":
            prompt = PROMPT_NO_OBJECT_BANK.format(
                substeps=substeps_json,
                substep_count=len(substeps),
                allowed_verbs=allowed_verbs_str
            )
        elif config_name == "no_action_bank":
            prompt = PROMPT_NO_ACTION_BANK.format(
                substeps=substeps_json,
                substep_count=len(substeps),
                allowed_objects=allowed_objects_str
            )
        elif config_name == "no_banks":
            prompt = PROMPT_NO_BANKS.format(
                substeps=substeps_json,
                substep_count=len(substeps)
            )
        else:
            raise ValueError(f"Unknown config: {config_name}")
        
        # Call LLM
        response = call_llm(prompt, model)
        prediction_data = json.loads(response)
        
        predicted_action = prediction_data.get("predicted_action", "")
        predicted_verb = prediction_data.get("verb", "")
        predicted_object = prediction_data.get("object", "")
        reasoning = prediction_data.get("reasoning", "")
        
        latency = time.time() - start_time
        
        return PredictionResult(
            segment_id=segment_id,
            ground_truth=ground_truth,
            predicted_action=predicted_action,
            predicted_verb=predicted_verb,
            predicted_object=predicted_object,
            reasoning=reasoning,
            latency=latency,
            error=""
        )
        
    except Exception as e:
        latency = time.time() - start_time
        error_msg = f"Error: {str(e)}"
        
        return PredictionResult(
            segment_id=segment_id,
            ground_truth=ground_truth,
            predicted_action="",
            predicted_verb="",
            predicted_object="",
            reasoning="",
            latency=latency,
            error=error_msg
        )


def compute_metrics(results: List[PredictionResult]) -> Dict:
    """Compute accuracy metrics from results."""
    if not results:
        return {
            'total': 0,
            'verb_accuracy': 0.0,
            'object_accuracy': 0.0,
            'combined_accuracy': 0.0,
            'correct_verbs': 0,
            'correct_objects': 0,
            'correct_combined': 0,
            'avg_latency': 0.0,
            'errors': 0
        }
    
    correct_verbs = 0
    correct_objects = 0
    correct_combined = 0
    total_latency = 0.0
    errors = 0
    
    for r in results:
        if r.error:
            errors += 1
            continue
        
        gt_parts = r.ground_truth.split(' ', 1)
        gt_verb = gt_parts[0] if len(gt_parts) > 0 else ""
        gt_object = gt_parts[1] if len(gt_parts) > 1 else ""
        
        if r.predicted_verb == gt_verb:
            correct_verbs += 1
        if r.predicted_object == gt_object:
            correct_objects += 1
        if r.predicted_verb == gt_verb and r.predicted_object == gt_object:
            correct_combined += 1
        
        total_latency += r.latency
    
    total = len(results)
    valid = total - errors
    
    return {
        'total': total,
        'valid': valid,
        'verb_accuracy': correct_verbs / valid if valid > 0 else 0.0,
        'object_accuracy': correct_objects / valid if valid > 0 else 0.0,
        'combined_accuracy': correct_combined / valid if valid > 0 else 0.0,
        'correct_verbs': correct_verbs,
        'correct_objects': correct_objects,
        'correct_combined': correct_combined,
        'avg_latency': total_latency / valid if valid > 0 else 0.0,
        'errors': errors
    }


def run_ablation_study(
    segmented_results_file: str,
    output_dir: str = "ablation_results",
    model: str = "gpt-4o",
    max_segments: Optional[int] = None
):
    """Run ablation study on all configurations."""
    
    # Load segmented results (contains substeps from ActionFormer)
    print(f"Loading segmented results from {segmented_results_file}...")
    with open(segmented_results_file, 'r') as f:
        data = json.load(f)
    
    segments = data['results']
    
    if max_segments:
        segments = segments[:max_segments]
        print(f"Running ablation on first {max_segments} segments")
    else:
        print(f"Running ablation on all {len(segments)} segments")
    
    # Define configurations to test
    configs = [
        "full",             # Multistep + Object Bank + Action Bank
        "single_pass",      # No COT, but with banks
        "no_object_bank",   # COT + Action Bank only
        "no_action_bank",   # COT + Object Bank only
        "no_banks"          # COT only, no constraints
    ]
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Run each configuration
    all_results = {}
    
    for config in configs:
        print(f"\n{'='*80}")
        print(f"Running Configuration: {config.upper()}")
        print(f"{'='*80}")
        
        config_results = []
        
        for idx, segment in enumerate(segments, 1):
            segment_id = segment.get('segment_id', 'unknown')
            ground_truth = segment['ground_truth']
            filename = segment['filename']
            
            # Get substeps from ActionFormer predictions
            substeps = segment.get('substeps', [])
            
            print(f"[{idx}/{len(segments)}] Segment: {filename}")
            print(f"  Ground truth: {ground_truth}")
            print(f"  Substeps: {len(substeps)}")
            
            # Make prediction
            result = predict_with_config(
                substeps=substeps,
                config_name=config,
                segment_id=segment_id,
                ground_truth=ground_truth,
                model=model
            )
            
            print(f"  Predicted: {result.predicted_action}")
            print(f"  Latency: {result.latency:.2f}s")
            if result.error:
                print(f"  Error: {result.error}")
            
            config_results.append(result)
        
        # Compute metrics for this configuration
        metrics = compute_metrics(config_results)
        
        print(f"\n{config.upper()} Results:")
        print(f"  Total segments: {metrics['total']}")
        print(f"  Valid predictions: {metrics['valid']}")
        print(f"  Verb accuracy: {metrics['verb_accuracy']:.2%}")
        print(f"  Object accuracy: {metrics['object_accuracy']:.2%}")
        print(f"  Combined accuracy: {metrics['combined_accuracy']:.2%}")
        print(f"  Avg latency: {metrics['avg_latency']:.2f}s")
        print(f"  Errors: {metrics['errors']}")
        
        # Store results
        all_results[config] = {
            'metrics': metrics,
            'predictions': [
                {
                    'segment_id': r.segment_id,
                    'ground_truth': r.ground_truth,
                    'predicted_action': r.predicted_action,
                    'predicted_verb': r.predicted_verb,
                    'predicted_object': r.predicted_object,
                    'reasoning': r.reasoning,
                    'latency': r.latency,
                    'error': r.error
                }
                for r in config_results
            ]
        }
        
        # Save individual config results
        config_file = output_path / f"{config}_results.json"
        with open(config_file, 'w') as f:
            json.dump(all_results[config], f, indent=2)
        print(f"  Saved to: {config_file}")
    
    # Save comparison summary
    summary_file = output_path / "ablation_summary.json"
    summary = {
        'configurations': configs,
        'comparison': {
            config: all_results[config]['metrics']
            for config in configs
        }
    }
    
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n{'='*80}")
    print(f"ABLATION STUDY SUMMARY")
    print(f"{'='*80}")
    print(f"\n{'Config':<20} {'Verb Acc':<12} {'Object Acc':<12} {'Combined Acc':<15} {'Avg Latency':<12}")
    print(f"{'-'*80}")
    
    for config in configs:
        m = all_results[config]['metrics']
        print(f"{config:<20} {m['verb_accuracy']:<12.2%} {m['object_accuracy']:<12.2%} "
              f"{m['combined_accuracy']:<15.2%} {m['avg_latency']:<12.2f}s")
    
    print(f"\n✓ Full results saved to: {output_dir}/")
    print(f"✓ Summary saved to: {summary_file}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Run ablation study on prompt configurations')
    parser.add_argument(
        '--segmented_results',
        type=str,
        default='/home/ubuntu/actionformer/segmented_results.json',
        help='Path to segmented results JSON with ActionFormer predictions'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='/home/ubuntu/actionformer/ablation_results',
        help='Output directory for ablation results'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='gpt-4o',
        help='OpenAI model to use'
    )
    parser.add_argument(
        '--max_segments',
        type=int,
        default=None,
        help='Maximum number of segments to test (for quick testing)'
    )
    
    args = parser.parse_args()
    
    run_ablation_study(
        segmented_results_file=args.segmented_results,
        output_dir=args.output_dir,
        model=args.model,
        max_segments=args.max_segments
    )


if __name__ == '__main__':
    main()
