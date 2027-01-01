"""Recovery of frozen offline mathematical replay, no inference/training/data."""
import hashlib
import importlib.util
import json
import platform
import subprocess
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml

lane = Path(__file__).resolve().parent
repo = lane.parent.parent / "upstream"
pin = "81e0644e683cbc635b9a440bc894b524220ba0e7"
protocol_hash = hashlib.sha256((lane/"PROTOCOL.md").read_bytes()).hexdigest()
assert protocol_hash == "7d72523d1eed49dc724b6f1479f3122df0d443679211cddfa169a45f2cc5accf"
def git(*args): return subprocess.check_output(["git","-C",str(repo),*args])
assert git("rev-parse","HEAD").decode().strip()==pin
paths=["mdistiller/distillers/_common.py","mdistiller/distillers/SiNGER.py","configs/imagenet/vit/singer.yaml","README.md","LICENSE"]
sources={}
for p in paths:
    b=(repo/p).read_bytes()
    assert b==git("show",f"{pin}:{p}")
    sources[p]={"sha256":hashlib.sha256(b).hexdigest(),"git_blob":git("rev-parse",f"{pin}:{p}").decode().strip(),"bytes":len(b)}
cfg=yaml.safe_load((repo/paths[2]).read_text())
config=cfg["SiNGER"]
assert config["RANK"]==64 and config["NULL_THRES"]==.05 and config["METHOD"]=="singer"
assert cfg["DISTILLER"]["TEACHER"]=="vit_large" and cfg["DISTILLER"]["STUDENT"]=="vit_tiny"
assert cfg["DATASET"]["TYPE"]=="imagenet" and cfg["DATASET"]["INPUT_SIZE"]==[224,224]
assert config["M_LAYERS"]==[17] and config["OUTLIER_Q"]==.97
spec=importlib.util.spec_from_file_location("native",repo/paths[0])
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
torch.set_num_threads(1); torch.set_num_interop_threads(1)
TOL=1e-10

def factors(n):
    l=np.zeros((n,n)); r=np.zeros_like(l)
    for i in range(n//2):
        a,b=i,n-1-i
        l[a,a]=l[b,b]=3/5
        l[a,b],l[b,a]=-4/5,4/5
        c,d=(2*i-2)%n,(2*i-1)%n
        r[c,2*i]=r[d,2*i+1]=5/13
        r[c,2*i+1],r[d,2*i]=-12/13,12/13
    return l,r

def e(a,b): return float(np.max(np.abs(a-b)))
def op(a): return float(np.linalg.norm(a,2))
def gram_op(a): return float(np.sqrt(max(0,np.linalg.eigvalsh(a@a.T)[-1])))
def expect(a,b): assert e(np.asarray(a),np.asarray(b))<TOL

fixtures={
"pure_null":([3,2,1,.4,0,0],2,[4,5]),
"near_null":([3,2,1,.4,.031,.013],2,[4,5]),
"near_null_released_rank64":(np.r_[np.linspace(2,.2,16),np.linspace(.04,.008,64)],64,list(range(16,80))),
"overfull":([3,2,1,.04,.03,.01],2,[3,4])}
results={}
for name,(s,rk,ids) in fixtures.items():
    s=np.array(s); n=len(s); l,r=factors(n)
    expect(l.T@l,np.eye(n)); expect(r.T@r,np.eye(n))
    w=(l*s)@r.T
    x=(np.arange(3*n,dtype=float).reshape(3,n)%11-5)/7
    paper=np.arange(n-rk,n)
    assert np.array_equal(np.flatnonzero(s<.05)[:rk],ids)
    D=np.diag(np.isin(np.arange(n),ids).astype(float))
    E=np.diag(np.isin(np.arange(n),paper).astype(float))
    q=l@D@l.T; p=l@E@l.T
    # Second analytical implementation independently sums known column outer products.
    q2=sum((np.outer(l[:,i],l[:,i]) for i in ids),np.zeros((n,n)))
    p2=sum((np.outer(l[:,i],l[:,i]) for i in paper),np.zeros((n,n)))
    expect(q,q2); expect(p,p2)
    with torch.no_grad():
        a=mod.SiNGERAdapter(torch.tensor(w),rank=rk,threshold=.05,method="singer")
        yi,delta=a(torch.eye(n,dtype=torch.float64),True)
        y,dx=a(torch.tensor(x),True)
        expect(a(torch.tensor(x)).numpy(),y.numpy())
        assert a.W_d.device.type=="cpu" and a.W_d.dtype==torch.float64
    d=delta.numpy(); y=y.numpy()
    nr=op(d@w); pr=op(p@w)
    expect(nr,gram_op(d@w)); expect(pr,gram_op(p@w))
    checks={"projector":e(d,q),"identity_output":e(yi.numpy(),np.eye(n)+q),"fixed_delta":e(dx.numpy(),x@q),
            "fixed_output":e(y,x+x@q),"symmetry":e(d,d.T),"idempotence":e(d@d,d),
            "native_residual":abs(nr-max(s[ids])),"paper_residual":abs(pr-max(s[paper]))}
    assert max(checks.values())<TOL
    neg={"right_not_left":e(d,r@D@r.T),"identity_only":e(y,x),"largest_modes":e(d,l@np.diag(np.arange(n)<rk)@l.T)}
    assert min(neg.values())>.01
    metrics={"projector_operator":op(d-p),"projector_fro":float(np.linalg.norm(d-p,"fro")),
             "projector_maxabs":e(d,p),"fixed_input_output_maxabs":e(y,x+x@p),
             "fixed_input_output_fro":float(np.linalg.norm(y-x-x@p,"fro"))}
    if name=="overfull":
        expect(nr,.04); expect(pr,.03); expect(metrics["projector_operator"],1.)
        expect(metrics["projector_fro"],np.sqrt(2)); expect(metrics["projector_maxabs"],.64)
        expect(metrics["fixed_input_output_maxabs"],.45714285714285785)
        expect(metrics["fixed_input_output_fro"],.9827076298239915)
    else: expect(metrics["projector_maxabs"],0); expect(metrics["fixed_input_output_maxabs"],0)
    results[name]={"native_selected":s[ids].tolist(),"paper_selected":s[paper].tolist(),
                   "native_residual":nr,"paper_residual":pr,"checks":checks,"negative_controls":neg,**metrics}

optional={}
for name,values in {"underfull":[3,2,1,.4,.2,.01],"none":[3,2,1,.4,.2,.1]}.items():
    l,r=factors(len(values)); w=(l*np.array(values))@r.T
    def once():
        with warnings.catch_warnings(record=True) as ws,torch.random.fork_rng(devices=[]),torch.no_grad():
            warnings.simplefilter("always");torch.manual_seed(2027)
            a=mod.SiNGERAdapter(torch.tensor(w),rank=2,threshold=.05,method="singer")
            _,d=a(torch.eye(len(values),dtype=torch.float64),True)
            return d.numpy(),a.W_u.detach().numpy(),[str(v.message) for v in ws]
    d,u,warnings1=once();d2,u2,warnings2=once()
    assert np.array_equal(d,d2) and np.array_equal(u,u2) and warnings1==warnings2
    expect(np.linalg.norm(u,axis=1),np.ones(2))
    assert op(d@w)>.05 and bool(warnings1)==(name=="none")
    optional[name]={"residual":op(d@w),"warnings":warnings1,"seed":2027}
print(json.dumps({"pin":pin,"protocol_sha256":protocol_hash,"sources":sources,
   "config":{k:config[k] for k in ["RANK","NULL_THRES","OUTLIER_Q","M_LAYERS","METHOD"]},
   "software":{"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,"yaml":yaml.__version__,"threads":torch.get_num_threads()},
   "fixtures":results,"optional_seeded_padding":optional},indent=2))
