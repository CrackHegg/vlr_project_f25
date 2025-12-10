import torch
import numpy as np
import glob
import os

files = glob.glob("*.pt")

for f in files:
    arr = torch.load(f, map_location='cpu')
    arr = arr.float().numpy()  # ensure numpy array
    out = f.replace(".pt", ".npy")
    np.save(out, arr)
    print("Converted:", f, "→", out)
