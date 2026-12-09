"""Install the bundle into existing HAR_project_v2/hf_space without altering old models."""
import argparse,datetime,json,pathlib,shutil,subprocess,sys
HERE=pathlib.Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--app',type=pathlib.Path,required=True,help='hf_space directory');p.add_argument('--seed',type=int,choices=[0,1,2],help='optional: install only this seed per version; default all three')
a=p.parse_args();app=a.app.resolve()
core=app/'har_core.py'; manifest=app/'assets'/'manifest.json'
assert core.is_file() and manifest.is_file(),'--app must be the hf_space directory'
s=core.read_text();m=json.loads(manifest.read_text())
assert m['channels']==[f'{g}_{d}' for g in ('body_acc','body_gyro','total_acc') for d in 'xyz']
assert m['activities']==['WALKING','WALKING_UPSTAIRS','WALKING_DOWNSTAIRS','SITTING','STANDING','LAYING'] and m['fs']==50 and m['win']==128
old_builder='    a = e["arch"]\n    if e["family"] == "cnn":'
new_builder='    a = e["arch"]\n    if e["family"] == "phone_cnn_v22":\n        from phone_models_v22 import PhoneCNN\n        return lambda: PhoneCNN(DilatedResCNN, e["width"], a["in_ch"], a["mode"])\n    if e["family"] == "cnn":'
old_norm='    X = torch.from_numpy(normalize(windows, NORM_MEAN, NORM_STD)).to(next(model.parameters()).device)'
new_norm='    X = torch.from_numpy(windows.astype(np.float32, copy=False) if getattr(model, "takes_raw_windows", False) else normalize(windows, NORM_MEAN, NORM_STD)).to(next(model.parameters()).device)'
for old,new in [(old_builder,new_builder),(old_norm,new_norm)]:
    if new in s:continue
    if s.count(old)!=1:raise SystemExit('The app source differs from the tested version. See README manual integration; no files changed.')
    s=s.replace(old,new,1)
entries=json.loads((HERE/'model_entries.json').read_text());entries=[e for e in entries if a.seed is None or e['seed']==a.seed]
backup=app/('backup_before_v22_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));backup.mkdir()
shutil.copy2(core,backup/'har_core.py');shutil.copy2(manifest,backup/'manifest.json')
if (app/'phone_models_v22.py').exists():shutil.copy2(app/'phone_models_v22.py',backup/'phone_models_v22.py')
for e in entries:
    f=app/'assets'/e['file']
    if f.exists():shutil.copy2(f,backup/f.name)
added=[e['name'] for e in entries]
m['models']=[e for e in m['models'] if e['name'] not in added]+entries
try:
    shutil.copy2(HERE/'phone_models_v22.py',app/'phone_models_v22.py')
    for e in entries:shutil.copy2(HERE/'weights'/e['file'],app/'assets'/e['file'])
    core.write_text(s);manifest.write_text(json.dumps(m,indent=1))
    code='''import numpy as np, har_core as h
for n in %r:
    model=h.get_model(n)
    p,prob=h.predict_batched(model,np.zeros((2,9,128),np.float32))
    assert p.shape==(2,) and prob.shape==(2,6) and np.allclose(prob.sum(1),1)
print('Strict loading and raw-window inference PASS:', %r)
'''%(added,added)
    subprocess.run([sys.executable,'-c',code],cwd=app,check=True)
except BaseException:
    shutil.copy2(backup/'har_core.py',core);shutil.copy2(backup/'manifest.json',manifest)
    if (backup/'phone_models_v22.py').exists():shutil.copy2(backup/'phone_models_v22.py',app/'phone_models_v22.py')
    else:(app/'phone_models_v22.py').unlink(missing_ok=True)
    for e in entries:
        f=app/'assets'/e['file']
        if (backup/f.name).exists():shutil.copy2(backup/f.name,f)
        else:f.unlink(missing_ok=True)
    raise
print('Installed',len(entries),'models. Backup:',backup)
print('Restart the app. Use the normal full dashboard, and select All models on the recorder.')
