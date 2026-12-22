"""Offline SutureBot2 route comparison. Run beside act.py. No robot commands or training."""
from pathlib import Path
import csv,json,hashlib,sys,time
from collections import defaultdict,Counter
import numpy as np

ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def write(p,rs):
    if not rs:return
    t=p.with_suffix(".tmp")
    with t.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)
    t.replace(p)
def check(ok,msg):
    if not ok:raise ValueError(msg)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def gates(p,mode):
    check(len(p)==len(mode)>0 and np.isfinite(p).all() and p.min()>=-1e-6 and p.max()<=1.000001,"Invalid route")
    p=np.clip(p,0,1)
    g={"D":mode,"soft":p}
    for a in (.25,.08):
        z=np.empty_like(p,dtype=float)
        v=float(p[0])
        for i,x in enumerate(p):
            v+=a*(float(x)-v)
            z[i]=v
        g["ema"+str(a)]=z
    for hi,n in ((.7,3),(.85,6),(.9,12)):
        z=np.zeros(len(p),np.int8)
        state=count=0
        for i,x in enumerate(p):
            opposite=x<=1-hi if state else x>=hi
            count=count+1 if opposite else 0
            if count>=n:
                state=1-state
                count=0
            z[i]=state
        g[f"hold{hi}_{n}"]=z
    return g

def boundaries(routes,ref,out):
    if not ref.exists():
        print("No boundary_reference.csv. Skipping manual boundary audit.")
        return
    audit=[]
    for r in rows(ref):
        if not all(r.get(k,"").strip() for k in ("fine_lo","fine_hi")):continue
        k=r["episode"]
        if k not in routes:continue
        a,b,l,h=[int(r[t]) for t in ("start","end_exclusive","fine_lo","fine_hi")]
        for name,g in routes[k].items():
            check(0<=a<=l<=h<b<=len(g),"Invalid reference "+k)
            # For continuous gates this is a diagnostic threshold only.
            x=np.asarray(g[a:b])>=.5
            idx=np.flatnonzero(x)
            t=a+int(idx[0]) if len(idx) else None
            e=None if t is None else t-min(h,max(t,l))
            status="missing" if t is None else "early" if e<0 else "late" if e>0 else "hit"
            audit.append(dict(episode=k,start=a,end_exclusive=b,lo=l,hi=h,method=name,first_fine=t,
                signed_frames=e,status=status,switches=int(np.count_nonzero(np.diff(x))),starts_fine=int(x[0])))
    write(out/"boundary_detail.csv",audit)
    stats=[]
    for m in sorted(set(r["method"] for r in audit)):
        a=[r for r in audit if r["method"]==m]
        c=Counter(r["status"] for r in a)
        errors=[abs(r["signed_frames"]) for r in a if r["signed_frames"] is not None]
        stats.append(dict(method=m,n=len(a),hit=c["hit"],early=c["early"],late=c["late"],missing=c["missing"],
            median_abs_detected=np.median(errors) if errors else "",starts_fine=sum(r["starts_fine"] for r in a),
            switches=sum(r["switches"] for r in a)))
    write(out/"boundary_summary.csv",stats)
    for r in stats:print("Boundary",r["method"],r["hit"],"/",r["n"],"missing",r["missing"],flush=True)

    return bool(stats)

def predict(ep,models,norm,chunk,batch,device,cache):
    ds=act.Chunks([ep],ep.split,None,norm,chunk)
    path=cache/(ep.key+".npz")
    if not path.exists():
        parts=[]
        with torch.inference_mode():
            for rgb,s,y,*_ in act.DataLoader(ds,batch_size=batch):
                rgb,s=rgb.to(device),s.to(device)
                parts.append(np.stack([y[:,0].numpy()]+[net(rgb,s)[0][:,0].cpu().numpy() for net in models],axis=1))
        v=np.concatenate(parts)
        check(np.isfinite(v).all(),"Nonfinite predictions")
        tmp=path.with_suffix(".tmp.npz")
        np.savez(tmp,v=v,frames=ds.anchors[:,1])
        tmp.replace(path)
    with np.load(path) as f:
        v=f["v"]
        check(v.shape==(len(ds),4,20) and np.isfinite(v).all() and np.array_equal(f["frames"],ds.anchors[:,1]),"Invalid cache "+str(path))
    return ds.anchors[:,1],v

POS=[0,1,2,10,11,12]
JAW=[9,19]
ROT=[i for i in range(20) if i not in POS+JAW]
def blend(v,w):
    return v[:,2]+np.asarray(w,dtype=np.float32).reshape(-1,1)*(v[:,3]-v[:,2])
def candidates(v,g):
    yield "E",v[:,1]
    yield "coarse_only",v[:,2]
    yield "fine_only",v[:,3]
    for p in (.25,.5,.75):yield "fixed"+str(p),blend(v,p)
    for m,w in g.items():yield m,blend(v,w)
def tune(dev):
    scores=defaultdict(list)
    for v,g in dev:
        for m,y in candidates(v,g):
            scores[m].append(np.abs(y-v[:,0]).mean(axis=1))
    means={m:float(np.concatenate(x).mean()) for m,x in scores.items()}
    best=lambda names:min(names,key=means.get)
    return means, best([m for m in means if m.startswith("fixed") or m.endswith("_only")]),best(list(dev[0][1]))
def metrics(y,t,norm):
    base=act.errors(y,t,norm).mean(axis=0,dtype=np.float64)
    diff=np.abs(y-t)
    contrib=[diff[:,ids].sum(axis=1).mean(dtype=np.float64)/20 for ids in (POS,ROT,JAW)]
    check(np.allclose(sum(contrib),base[0],atol=1e-6),"MAE decomposition failed")
    return np.r_[base,contrib]
FIELDS=["mae","position_mm","rotation_deg","jaw_rad","position_mae_part","rotation_mae_part","jaw_mae_part"]
def summarize(groups,out):
    summary=[];changes=[]
    for key,items in groups.items():
        weights=[n for n,r in items]
        avg={m:np.average([r[m] for n,r in items],axis=0,weights=weights) for m in items[0][1]}
        for m,x in avg.items():
            summary.append(dict(group=key,episodes=len(items),anchors=sum(weights),method=m,**dict(zip(FIELDS,x))))
        for a,b in [("D","E"),("jaw_E","E"),("jaw_E","D"),("gate_dev","D"),("gate_dev","fixed_dev"),("gate_dev","E"),("gate_jaw_E","E"),("gate_jaw_E","fixed_jaw_E"),("soft","D")]:
            delta=avg[b]-avg[a]
            wins=sum(r[a][0]<r[b][0]-1e-8 for n,r in items)
            changes.append(dict(group=key,method=a,reference=b,episodes=len(items),wins=wins,
                gain_pct=100*delta[0]/avg[b][0] if avg[b][0] else "",**dict(zip(["reduction_"+f for f in FIELDS],delta))))
        if key in ("test","test_fausto","b4","b5"):
            print(key," ".join(f"{m}={x[0]:.7f}" for m,x in avg.items()))
    write(out/"route_summary.csv",summary)
    write(out/"route_contrasts.csv",changes)

def main():
    paths=[p.parent.parent for p in ROOT.glob("*/controls_ef_72_v1/comparison_A_F.csv")]
    if len(sys.argv)>1:paths=[p for p in paths if p==Path(sys.argv[1]).resolve()]
    check(len(paths)==1,f"Pass the 72-demo run folder as argument. Found {paths}")
    base=paths[0];d=base/"hmm20_warm_v1";e=base/"controls_ef_72_v1"
    src=ROOT/"hmm20_full_expanded";prep=ROOT/"prepared_expanded"
    cfg=read(base/"run_settings.json");meta=cfg["data"]
    check(sum(r["split"]=="train" for r in meta["episodes"])==72,"Expected 72 training demos")
    keys=[r for r in meta["episodes"] if r["split"] in ("dev","test","test_fausto")]
    files=[e/"E_plain.pt",d/"coarse.pt",d/"fine.pt"]
    stamp=dict(weights=[digest(f) for f in files],route=digest(src/"hmm.json"),code=digest(ROOT/"act.py"),settings=digest(base/"run_settings.json"),
               routes={r["key"]:digest(src/(r["key"]+".npz")) for r in keys})
    check(stamp["route"]==read(d/"settings.json")["route_id"],"Changed HMM20")
    out=base/"route_audit_72_v1";cache=out/"cache";cache.mkdir(parents=True,exist_ok=True)
    print("Output",out,flush=True)
    manifest=out/"manifest.json"
    if manifest.exists():check(read(manifest)==stamp,"Source changed. Rename previous route_audit_72_v1 to preserve it.")
    else:manifest.write_text(json.dumps(stamp,indent=2),encoding="utf8")
    routes={}
    for r in keys:
        k=r["key"]
        with np.load(src/(k+".npz")) as f:routes[k]=gates(f["probability"],f["mode"])
    has_bounds=boundaries(routes,ROOT/"boundary_reference.csv",out)
    torch.set_num_threads(4)
    device="cuda" if torch.cuda.is_available() else "cpu"
    episodes=[act.Episode(prep,src,meta,r) for r in meta["episodes"]]
    norm=act.normalization(episodes)
    models=[]
    for i,p in enumerate(files):
        ck=torch.load(p,map_location="cpu",weights_only=True)
        check(ck["config"]["data"]==meta and ck["route_id"]==(None if i==0 else stamp["route"]),"Wrong checkpoint "+str(p))
        model=act.ACT(cfg["chunk"],len(meta["views"]))
        model.load_state_dict(ck["state_dict"])
        models.append(model.to(device).eval())
    def run(ep):
        f,v=predict(ep,models,norm,cfg["chunk"],cfg["batch"],device,cache)
        return v,{m:w[f] for m,w in routes[ep.key].items()}
    dev=[run(ep) for ep in episodes if ep.split=="dev"]
    scores,fixed,gate=tune(dev)
    write(out/"dev_selection.csv",[dict(method=m,dev_mae=x,selected_gate=int(m==gate),selected_fixed=int(m==fixed)) for m,x in scores.items()])
    print("Dev selected gate",gate,"fixed",fixed,flush=True)
    prior={(r["group"],r["method"][0]):r for r in rows(e/"comparison_A_F.csv")}
    groups=defaultdict(list)
    start=time.monotonic()
    tests=[ep for ep in episodes if ep.split in ("test","test_fausto")]
    for i,ep in enumerate(tests,1):
        k=ep.key;v,g=run(ep)
        preds={m:y for m,y in candidates(v,g) if m in ("E","D","soft",fixed,gate)}
        preds["fixed_dev"]=preds[fixed];preds["gate_dev"]=preds[gate]
        for name,source in [("jaw_E","D"),("gate_jaw_E","gate_dev"),("fixed_jaw_E","fixed_dev")]:
            y=preds[source].copy();y[:,JAW]=v[:,1,JAW];preds[name]=y
        result={m:metrics(y,v[:,0],norm) for m,y in preds.items()}
        for m in ("D","E"):
            r=prior[k,m]
            check(len(v)==int(r["anchors"]) and abs(result[m][0]-float(r["normalized_mae"]))<1e-5,"Baseline mismatch "+k+" "+m)
        for key in (ep.split,k.split("_")[0],k):groups[key].append((len(v),result))
        print(f"{i}/{len(tests)} {k} ETA {(time.monotonic()-start)*(len(tests)-i)/i/60:.1f} min",flush=True)
    for s,num,n in (("test",11,49323),("test_fausto",21,84905)):
        check(len(groups[s])==num and sum(t for t,x in groups[s])==n,"Incomplete "+s)
    summarize(groups,out)
    import zipfile
    names=["route_summary","route_contrasts","dev_selection"]
    if has_bounds:names.extend(["boundary_summary","boundary_detail"])
    archive=out/"route_audit_72.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for name in names:z.write(out/(name+".csv"),name+".csv")
    print("Saved",archive,flush=True)
if __name__=="__main__":
    import act,torch
    main()
