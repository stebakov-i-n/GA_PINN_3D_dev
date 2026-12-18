"""Reapply the exact centers associated with a fixed CLS after point resampling."""
from pathlib import Path
import hashlib
import torch

TARGET = "0096_A_AO_COA/1_1.stl"
STL_SHA256 = "82bea85f64a1680977a00e7118af7d4b7cc0e175f67513e968d939155a20728b"


def reference_centers(dataset, case, direction, out, sampled):
    if case != TARGET or direction != "forward":
        raise ValueError("This fixed CLS is for 0096_A_AO_COA/1_1.stl forward only.")
    if hashlib.sha256((Path(dataset) / case).read_bytes()).hexdigest() != STL_SHA256:
        raise ValueError("The fixed CLS requires the original STL.")
    if out.shape != (1, 6) or not torch.allclose(out, sampled, rtol=0, atol=0.005):
        raise ValueError("Cache and fixed-CLS cap centers disagree. Check case and direction.")
    return out[0, :3].clone(), out[0, 3:].clone()
