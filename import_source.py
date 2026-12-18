"""Convert the released original 139200-epoch source into the portable format."""
from pathlib import Path
import argparse,base64,hashlib,io,json,zipfile
import torch
SOURCE_SHA256="816e449e0ffcbced64ee37866103a8daa990596d23bc2f8e52fe84c2c3091ef3"

def convert(source,out):
    source=Path(source)
    if hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise ValueError("Expected the released full 139200-epoch adaptation source archive.")
    with zipfile.ZipFile(source) as z:
        load=lambda name:torch.load(io.BytesIO(z.read(name)),map_location="cpu",weights_only=False)
        meta=json.loads(z.read("s0meta_snapshot.json"));s=meta["state"];rt=s["stage11"]
        assert meta["epochs_done"]==139200 and s["stage58"]["H22_alpha"]==0
        state=dict(format="ispras-hard-v1",epoch=139200,mode="COMBINED_NOH22",
            model=load("model_snapshot.pth"),optimizer=load("optimizer_snapshot.pth"),scheduler=load("scheduler_snapshot.pth"),history=[],
            original_history=json.loads(z.read("history_snapshot.json")),
            norms={"_res0":120.76933975219727,"phi_bnd":0.001822781964438036},
            objectives=s,adaptive=s["stage58"],
            rng=torch.load(io.BytesIO(base64.b64decode(rt["rng"])),map_location="cpu",weights_only=False),
            runtime={k:rt[k] for k in ("calibration","step_count","explosions")})
    assert state["scheduler"]["last_epoch"]==130000 and len(state["optimizer"]["state"])==87
    torch.save(state,out)
    return state

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    convert(a.source,a.out)
if __name__=="__main__":main()
