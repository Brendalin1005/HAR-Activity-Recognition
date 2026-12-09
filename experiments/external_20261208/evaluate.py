"""Analyze the Dec 8 guided recorder export, without exporting private raw data.

Usage: python evaluate.py /path/to/recordings.zip --out /path/to/aggregate
Only CSV/JSON metadata and saved predictions are read; no model re-inference.
"""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import re
import statistics as st
import zipfile

CLASSES = ("WALKING","WALKING_UPSTAIRS","WALKING_DOWNSTAIRS","SITTING","STANDING","LAYING")
SESSIONS = {"Normal_except_stairs":("waist","nonstairs"),"Normal_stairs":("waist","stairs"),
            "Pocket_except_stairs":("pocket","nonstairs"),"Pocket_stairs":("pocket","stairs")}

def read_csv(z,path):
    return list(csv.DictReader(io.StringIO(z.read(path).decode("utf-8-sig"))))

def metrics(rows,model):
    cm=Counter((r["true"],r["pred_"+model]) for r in rows)
    support={a:sum(cm[a,b] for b in CLASSES) for a in CLASSES}
    rec={a:cm[a,a]/support[a] if support[a] else None for a in CLASSES}
    f1={a:2*cm[a,a]/(support[a]+sum(cm[b,a] for b in CLASSES)) if support[a] else None for a in CLASSES}
    return dict(n=len(rows),accuracy=sum(cm[a,a] for a in CLASSES)/len(rows),
                macro_f1=st.mean(x for x in f1.values() if x is not None),
                **{"recall_"+a:rec[a] for a in CLASSES}),cm,support

def write(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main(zip_path,out):
    out.mkdir(parents=True,exist_ok=True)
    groups={};quality=[];counts=[]; models=None
    with zipfile.ZipFile(zip_path) as z:
        for name,(placement,task) in SESSIONS.items():
            files=[n for n in z.namelist() if re.search(r"/20261208-\d+_"+name+r"/predictions\.csv$",n)]
            assert len(files)==1,(name,files)
            base=files[0].rsplit("/",1)[0]+"/"
            labels=read_csv(z,base+"labels.csv")
            result=json.loads(z.read(base+"result.json"))
            rows=read_csv(z,files[0])
            available=[c[5:] for c in rows[0] if c.startswith("pred_")]
            assert len(available)==14 and available==result["models"]
            if models is None: models=available
            assert models==available
            assert len(rows)==result["n_windows"]
            center=[]; strict=[]
            for r in rows:
                t,a,b=map(float,(r["t_center_s"],r["t_start_s"],r["t_end_s"]))
                matches=[l for l in labels if float(l["start_s"])<=t<float(l["end_s"])]
                if not matches: continue
                assert len(matches)==1
                l=matches[0]; assert l["activity"]==r["true"],(name,t,r["true"],l)
                assert all(r["pred_"+m] in CLASSES for m in models)
                for m in models:
                    probs={c:float(r[f"p_{m}_{c}"]) for c in CLASSES}
                    assert abs(sum(probs.values())-1)<0.001
                    assert max(probs.values())-probs[r["pred_"+m]]<0.0001
                center.append(r)
                if a>=float(l["start_s"])+1 and b<=float(l["end_s"])-1 and a>=10:
                    strict.append(r)
            groups[name]={"center_label":center,"strict_no_calibration":strict}
            quality.append(dict(placement=placement,task=task,total_windows=len(rows),center_labeled=len(center),
                           strict_no_calibration=len(strict),warning_count=len(result["warnings"])))
    group_names={name:[name] for name in SESSIONS}
    group_names.update({p:[n for n,(pl,_) in SESSIONS.items() if pl==p] for p in ("waist","pocket")})
    group_names["all"]=list(SESSIONS)
    per_seed=[];confusion=[]
    for protocol in ("center_label","strict_no_calibration"):
        for group,names in group_names.items():
            rows=[r for n in names for r in groups[n][protocol]]
            for model in models:
                m,cm,support=metrics(rows,model)
                family=re.sub(r"-s[0-9]+$","",model)
                per_seed.append(dict(protocol=protocol,group=group,model=model,family=family,**m))
                if group in ("waist","pocket","all"):
                    for a in CLASSES:
                        confusion.append(dict(protocol=protocol,group=group,model=model,family=family,true=a,
                                              **{"pred_"+b:cm[a,b] for b in CLASSES}))
                if model==models[0]:
                    counts.append(dict(protocol=protocol,group=group,n=len(rows),**support))
    summary=[]
    keys=list(dict.fromkeys((r["protocol"],r["group"],r["family"]) for r in per_seed))
    for protocol,group,family in keys:
        rows=[r for r in per_seed if (r["protocol"],r["group"],r["family"])==(protocol,group,family)]
        outrow=dict(protocol=protocol,group=group,family=family,n=rows[0]["n"],n_seeds=len(rows))
        for k in ("accuracy","macro_f1",*("recall_"+a for a in CLASSES)):
            vals=[r[k] for r in rows if r[k] is not None]
            outrow[k+"_mean"]=st.mean(vals) if vals else None
            outrow[k+"_sd"]=st.stdev(vals) if len(vals)>1 else None
            outrow[k+"_min"]=min(vals) if vals else None
        summary.append(outrow)
    for name,rows in [("quality.csv",quality),("counts.csv",counts),("per_seed.csv",per_seed),("summary.csv",summary),("confusion.csv",confusion)]:
        write(out/name,rows)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("zip",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();main(a.zip,a.out)
