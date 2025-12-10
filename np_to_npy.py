import os
import torch
import numpy as np

FOLDER = "omnivore_features_flat"

for fname in os.listdir(FOLDER):
    if fname.endswith(".pt"):
        path = os.path.join(FOLDER, fname)

        print("Loading:", path)
        data = torch.load(path, map_location="cpu")   # this is a dict

        if "features" not in data:
            print("[SKIP] no 'features' key found")
            continue

        feat = data["features"]   # the tensor
        arr = feat.numpy()        # convert to numpy

        out = os.path.join(FOLDER, fname.replace(".pt", ".npy"))
        np.save(out, arr)

        print("Saved:", out)
