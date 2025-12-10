import json

GOALSTEP_JSON = "goalstep_train_cooking_reduced_descriptions.json"
OUTPUT_ANNOTATION = "ego4d_actionformer_annotations_reduced.json"

FEATURE_STRIDE_SECONDS = 16 / 30.0


def sec_to_feat_idx(t):
    """Convert seconds → integer feature index."""
    return int(round(t / FEATURE_STRIDE_SECONDS))


def extract_segments(node, arr):
    if node.get("step_description") and "start_time" in node:
        arr.append({
            "label": node["step_description"],
            "start": node["start_time"],
            "end": node["end_time"]
        })
    for child in node.get("segments", []):
        extract_segments(child, arr)


def main():
    print("Loading:", GOALSTEP_JSON)
    with open(GOALSTEP_JSON, "r") as f:
        data = json.load(f)

    output = {"version": "ActionFormer annotated Ego4D", "database": {}}

    label_set = set()

    print("Extracting global vocabulary…")
    for vid in data["videos"]:
        segs = []
        for step in vid["segments"]:
            extract_segments(step, segs)
        for s in segs:
            label_set.add(s["label"])

    label_list = sorted(label_set)
    label_to_id = {l: i for i, l in enumerate(label_list)}

    print("Total classes:", len(label_list))

    print("Converting segments to integer feature indices…")
    for vid in data["videos"]:
        uid = vid["video_uid"]
        duration = vid["end_time"] - vid["start_time"]

        segs = []
        for step in vid["segments"]:
            extract_segments(step, segs)

        af_anns = []
        for s in segs:
            af_anns.append({
                "label": s["label"],
                "label_id": label_to_id[s["label"]],
                "segment": [
                    sec_to_feat_idx(s["start"]),
                    sec_to_feat_idx(s["end"])
                ]
            })

        output["database"][uid] = {
            "subset": "train",
            "duration": duration,
            "annotations": af_anns
        }

    print("Writing:", OUTPUT_ANNOTATION)
    with open(OUTPUT_ANNOTATION, "w") as f:
        json.dump(output, f, indent=2)

    with open("label_to_id.json", "w") as f:
        json.dump(label_to_id, f, indent=2)

    with open("id_to_label.json", "w") as f:
        json.dump({i: label for i, label in enumerate(label_list)}, f, indent=2)

    print("Done. Segments converted to integer feature indices.")


if __name__ == "__main__":
    main()
