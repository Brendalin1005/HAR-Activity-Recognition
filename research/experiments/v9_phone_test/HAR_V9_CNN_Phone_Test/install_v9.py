"""Install selected V9 weights into a COPY of teammate's app assets, without architecture edits."""
import argparse, copy, json, shutil, sys
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("deploy",type=Path)
p.add_argument("code",type=Path,help="directory containing har_core.py and assets/")
a=p.parse_args()
sys.path.insert(0,str(a.code.resolve()))
import har_core as h
import torch
assets=a.code/"assets"
old=json.loads((assets/"manifest.json").read_text())
patch=json.loads((a.deploy/"manifest_patch.json").read_text())
for k in ["norm_mean","norm_std","channels","activities","fs","win"]:
    if old[k]!=patch[k]: raise ValueError("manifest mismatch: "+k)
known={e["name"] for e in old["models"]}
for e in patch["models"]:
    if e["name"] in known or (assets/e["file"]).exists(): raise ValueError("V9 already exists; use an unmodified copy")
    m=h._builder(e)()
    m.load_state_dict(torch.load(a.deploy/e["file"],map_location="cpu",weights_only=True),strict=True)
    assert h.count_params(m)==e["n_params"]
    with torch.inference_mode(): assert m.eval()(torch.zeros(1,9,128)).shape==(1,6)
for e in patch["models"]:
    shutil.copyfile(a.deploy/e["file"],assets/e["file"])
backup=assets/"manifest_before_V9.json"
if not backup.exists(): shutil.copyfile(assets/"manifest.json",backup)
old["models"]+=patch["models"]
tmp=assets/"manifest.json.tmp"; tmp.write_text(json.dumps(old,indent=2)); tmp.replace(assets/"manifest.json")
print("V9 installed. Restart the app. Existing models unchanged.")
