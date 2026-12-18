"""Predict velocity and pressure at physical coordinates for a prepared CFD case."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import fixed_seed, geometry_inputs, stack
from model import CFDModel


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "data", "points", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--case", required=True, help="Relative segment name, e.g. 0096_A_AO_COA/1_1.stl")
    parser.add_argument("--direction", choices=["forward", "reverse"], default="forward")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_bytes())
    matches = [r for r in manifest["records"]
               if r["geometry"] == args.case and r["direction"] == args.direction]
    if len(matches) != 1:
        parser.error("Expected one prepared geometry and direction.")
    row = matches[0]
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    config = state["config"]
    model = CFDModel(**config["architecture"])
    model.load_state_dict(state["model"], strict=True)
    model.to(args.device).eval()
    with np.load(args.points, allow_pickle=False) as points:
        xyz = points["xyz_m"]
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not xyz.size or not np.isfinite(xyz).all():
        parser.error("xyz_m must contain finite physical coordinates in an N by 3 array.")
    # Only geometry and prescribed flow inputs are read from the prepared case.
    with np.load(args.data / row["file"], allow_pickle=False) as case:
        rng = np.random.default_rng(fixed_seed(row))
        inp = geometry_inputs(case, config, rng, np.eye(3, dtype=np.float32))
        x = ((xyz - case["center_m"]) / float(case["length_m"])).astype(np.float32)
        vin = float(case["vin"])
    batch = stack([inp], args.device)
    cls = model.encode(batch["cloud"], batch["labels"], batch["caps"])
    fields = []
    for q in torch.from_numpy(x).split(config["evaluation_chunk"]):
        v, p = model.decode(cls, q[None].to(args.device), batch["caps"], batch["geo"], batch["outlet_normal"])
        fields.append(torch.cat((v, p), dim=-1)[0].cpu().numpy())
    out = np.concatenate(fields)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, xyz_m=xyz, velocity_m_s=out[:, :3] * vin, pressure_pa=out[:, 3] * (140 * vin))
    print(f"Saved {len(out)} predictions to {args.out}")


if __name__ == "__main__":
    main()
