"""Append V8 to a COPY of the teammate app after results are reviewed."""
import argparse,json,shutil,sys,subprocess,tempfile
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("deploy",type=Path)
p.add_argument("code",type=Path,help="copy of the phone-app code directory")
a=p.parse_args()
deploy=a.deploy.resolve(); code=a.code.resolve(); assets=code/"assets"
manifest=assets/"manifest.json"; core=code/"har_core.py"
old=json.loads(manifest.read_text()); patch=json.loads((deploy/"manifest_patch.json").read_text())
for k in ["norm_mean","norm_std","channels","activities","fs","win"]:
 assert old[k]==patch[k], k+" mismatch"
names={e["name"] for e in old["models"]}
for e in patch["models"]:
 assert e["name"] not in names and not (assets/e["file"]).exists(),"V8 already installed"
src=core.read_text()
anchor='    if e["family"] == "v5_search":'
branch='''    if e["family"] == "v8_hierarchical":
        from hierarchical_models import HierarchicalHAR
        return lambda: HierarchicalHAR(_builder(e["base_spec"])(), MANIFEST["norm_mean"], MANIFEST["norm_std"], a["gate_blend"], a["gait_blend"])
'''
assert src.count(anchor)==1 and 'if e["family"] == "v8_hierarchical":' not in src
updated=src.replace(anchor,branch+anchor)
old["models"]+=patch["models"]
# Test on a temporary clone before altering destination.
with tempfile.TemporaryDirectory() as tmp:
 trial=Path(tmp)/"code"; shutil.copytree(code,trial,ignore=shutil.ignore_patterns("__pycache__"))
 (trial/"har_core.py").write_text(updated)
 shutil.copyfile(deploy/"hierarchical_models.py",trial/"hierarchical_models.py")
 for e in patch["models"]: shutil.copyfile(deploy/e["file"],trial/"assets"/e["file"])
 (trial/"assets/manifest.json").write_text(json.dumps(old,indent=2))
 check="""import torch,har_core as h
torch.set_num_threads(1)
names=[n for n in h.MODEL_NAMES if n.startswith('V8-')]
assert names
for n in names:
 m=h.get_model(n)
 with torch.inference_mode():
  z=m(torch.zeros(1,9,128))
  assert z.shape==(1,6) and torch.isfinite(z).all()
print('All V8 models loaded and passed forward checks.')
"""
 subprocess.run([sys.executable,"-c",check],cwd=trial,check=True)
for name,f in [("har_core_before_V8.py",core),("manifest_before_V8.json",manifest)]:
 backup=f.parent/name
 if not backup.exists(): shutil.copyfile(f,backup)
shutil.copyfile(deploy/"hierarchical_models.py",code/"hierarchical_models.py")
for e in patch["models"]: shutil.copyfile(deploy/e["file"],assets/e["file"])
core.write_text(updated)
tmp=manifest.with_suffix(".json.tmp");tmp.write_text(json.dumps(old,indent=2));tmp.replace(manifest)
print("Installed V8; restart app. Original models remain unchanged.")
