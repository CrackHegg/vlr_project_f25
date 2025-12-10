import json
import sys

def split_action(action):
    """Split 'verb object' into (verb, object)."""
    parts = action.split(" ", 1)
    verb = parts[0] if len(parts) > 0 else ""
    obj  = parts[1] if len(parts) > 1 else ""
    return verb.strip(), obj.strip()

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 calc_verb_object_acc.py results.json")
        return

    path = sys.argv[1]
    with open(path) as f:
        data = json.load(f)

    results = data["results"]

    correct_verb = 0
    correct_object = 0
    correct_both = 0
    total = len(results)

    for r in results:
        gt_v, gt_o = split_action(r["ground_truth"])
        pr_v, pr_o = split_action(r["predicted"])

        if gt_v == pr_v:
            correct_verb += 1
        if gt_o == pr_o:
            correct_object += 1
        if gt_v == pr_v and gt_o == pr_o:
            correct_both += 1

    print("\n===== ACCURACY REPORT =====")
    print(f"Total samples: {total}")
    print(f"Verb accuracy:    {correct_verb} / {total} = {correct_verb/total:.4f}")
    print(f"Object accuracy:  {correct_object} / {total} = {correct_object/total:.4f}")
    print(f"Combined accuracy:{correct_both} / {total} = {correct_both/total:.4f}")
    print("============================")

if __name__ == "__main__":
    main()
