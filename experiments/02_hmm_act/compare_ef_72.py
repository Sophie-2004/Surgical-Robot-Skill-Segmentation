"""SutureBot2 E/F controls. Run next to act.py. Reuse A-D, never update their files."""
import csv, hashlib, json, sys
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict

ROOT = Path(__file__).resolve().parent
LR, EPOCHS = 1e-5, 3

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def table(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    tmp.replace(path)

def locate():
    matches = []
    for p in ROOT.glob("*/run_settings.json"):
        if not (p.parent/"hmm7/raw.pt").is_file():
            continue
        s = read(p)
        if s.get("train_fraction")==1 and sum(r["split"]=="train" for r in s["data"]["episodes"])==72:
            matches.append(p.parent)
    if len(sys.argv)>1:
        matches = [p for p in matches if p==Path(sys.argv[1]).resolve()]
    if len(matches)!=1:
        raise RuntimeError(f"Expected one full 72-demo run. Pass its directory as argument. Found {matches}")
    return matches[0]

def save(data,path):
    tmp = path.with_suffix(".tmp")
    torch.save(data,tmp)
    tmp.replace(path)

def load(p):
    return torch.load(p,map_location="cpu",weights_only=True)

def fit(name,mode,episodes,norm,config,route,args,device,out,initial):
    torch.manual_seed(args.seed)
    model = act.ACT(args.chunk,len(config["data"]["views"])).to(device)
    model.load_state_dict(initial)
    opt = torch.optim.AdamW(model.parameters(),lr=LR)
    gen = torch.Generator().manual_seed(args.seed)
    tr,dev = [act.Chunks(episodes,s,mode,norm,args.chunk) for s in ("train","dev")]
    if not len(tr) or not len(dev):
        raise ValueError("Empty train/dev split")
    dl = act.DataLoader(dev,batch_size=args.batch)
    tl = act.DataLoader(tr,batch_size=args.batch,shuffle=True,generator=gen)
    last = out/(name+"_resume.pt")
    print(name,len(tr),"train",len(dev),"dev",flush=True)
    if last.exists():
        r = load(last)
        model.load_state_dict(r["model"])
        opt.load_state_dict(r["optimizer"])
        gen.set_state(r["shuffle"])
        torch.set_rng_state(r["rng"])
        if device=="cuda":
            torch.cuda.set_rng_state_all(r["gpu"])
        history,best = r["history"],r["best"]
        print("Resumed after epoch",history[-1]["epoch"])
    else:
        score = act.development_loss(model,dl,device)
        if not np.isfinite(score):
            raise ValueError("Invalid raw dev score")
        history = [dict(epoch=0,train_loss="",dev_first_step_mae=score)]
        best = dict(epoch=0,dev=score,state_dict=initial)
        print("Plain ACT dev",score,flush=True)
    for epoch in range(len(history),EPOCHS+1):
        model.train()
        total = 0.
        for i,(rgb,state,target,valid,*_) in enumerate(tl,1):
            rgb,state,target,valid = [x.to(device) for x in (rgb,state,target,valid)]
            pred,kl = model(rgb,state,target,valid)
            loss = act.nstart_loss(pred,target,valid)+args.kl*kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5)
            opt.step()
            total += loss.item()*len(rgb)
            if i%250==0:
                print(f"{name} epoch {epoch}/{EPOCHS} batch {i}/{len(tl)}",flush=True)
        score = act.development_loss(model,dl,device)
        if not np.isfinite(score):
            raise ValueError("Invalid dev score")
        history.append(dict(epoch=epoch,train_loss=total/len(tr),dev_first_step_mae=score))
        if score<best["dev"]:
            best = dict(epoch=epoch,dev=score,state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
        save(dict(model=model.state_dict(),optimizer=opt.state_dict(),history=history,best=best,
                  shuffle=gen.get_state(),rng=torch.get_rng_state(),
                  gpu=torch.cuda.get_rng_state_all() if device=="cuda" else []),last)
        table(out/(name+"_training.csv"),history)
        print(name,"epoch",epoch,"dev",score,"best",best["epoch"],flush=True)
    save(dict(best,config=config,route_id=route,finetune_lr=LR,finetune_epochs=EPOCHS),out/(name+".pt"))
    print(name,"selected epoch",best["epoch"],"(0 means plain ACT)")
    return best["epoch"]

import numpy as np
METRICS = ("normalized_mae","position_mm","rotation_deg","jaw_rad")
LABELS = ("A_plain","B_hmm7","C_hmm20","D_hmm20_warm","E_plain_warm","F_hmm7_warm")
SPLITS = ("test","test_fausto")

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def baseline(path,meta):
    src = {r["group"]:r for r in rows(path)}
    old = {}
    for r in meta["episodes"]:
        if r["split"] not in SPLITS:
            continue
        k = r["key"]
        v = src[k]
        x = np.array([[float(v[p+"_"+m]) for m in METRICS] for p in ("raw","hmm7","hmm20","new")])
        require(np.isfinite(x).all() and int(v["episodes"])==1, "Invalid A-D row "+k)
        old[k]=(r["split"],int(v["anchors"]),x)
    for split,total in zip(SPLITS,(49323,84905)):
        require(sum(n for s,n,x in old.values() if s==split)==total,"Wrong test set "+split)
    return old

def report(old,results,out):
    groups=defaultdict(list)
    for k,(s,n,x) in old.items():
        y=np.vstack([x,results[k]])
        for key in (s,k.split("_")[0],k):
            groups[key].append((n,y))
    summary, contrasts=[],[]
    for key in sorted(groups,key=lambda g:(g not in SPLITS,len(g),g)):
        n,values=zip(*groups[key])
        avg=np.average(values,axis=0,weights=n)
        meta=dict(group=key,episodes=len(n),anchors=sum(n))
        for i,label in enumerate(LABELS):
            summary.append(dict(**meta,method=label,**dict(zip(METRICS,avg[i]))))
        for i,j in ((3,4),(3,5),(4,0),(5,1),(3,0)):
            delta=np.array([x[j,0]-x[i,0] for x in values])
            contrasts.append(dict(**meta,method=LABELS[i],reference=LABELS[j],
                gain_mae_pct=100*(avg[j,0]-avg[i,0])/avg[j,0] if avg[j,0] else "",
                wins=int((delta>1e-8).sum()),ties=int((abs(delta)<=1e-8).sum()),
                losses=int((delta < -1e-8).sum()),
                **{"reduction_"+m:avg[j,t]-avg[i,t] for t,m in enumerate(METRICS)}))
        if len(n)>1:
            print(key,"A B C D E F MAE:",*(f"{v:.7f}" for v in avg[:,0]),flush=True)
    table(out/"comparison_A_F.csv",summary)
    table(out/"contrasts.csv",contrasts)
    print("Saved",out/"comparison_A_F.csv","and",out/"contrasts.csv")

def evaluate(episodes,norm,args,device,out,old,models):
    # Cache per episode. Each row is one prediction origin, first action only.
    directory=out/"frames"
    directory.mkdir(exist_ok=True)
    results={}
    for ep in episodes:
        if ep.key not in old:
            continue
        k=ep.key
        s,n,_=old[k]
        path=directory/(k+".csv")
        data=act.Chunks([ep],s,None,norm,args.chunk)
        require(len(data)==n,"Anchor mismatch "+k)
        if not path.exists():
            tmp=path.with_suffix(".tmp")
            with tmp.open("w",encoding="utf-8",newline="") as f, torch.inference_mode():
                w=csv.writer(f)
                w.writerow(["frame","hmm7_state"]+[label+"_"+m for label in ("E","F") for m in METRICS])
                for rgb,state,target,_,_,frame,mode in act.DataLoader(data,batch_size=args.batch):
                    rgb,state=rgb.to(device),state.to(device)
                    plain=models[0](rgb,state)[0][:,0]
                    routed=torch.empty_like(plain)
                    for i,model in enumerate(models[1:]):
                        mask=(mode==i).to(device)
                        if mask.any():
                            routed[mask]=model(rgb[mask],state[mask])[0][:,0]
                    gold=target[:,0].numpy()
                    err=np.hstack([act.errors(pred.cpu().numpy(),gold,norm) for pred in (plain,routed)])
                    require(np.isfinite(err).all(),"Invalid prediction "+k)
                    w.writerows((t,m,*v) for t,m,v in zip(frame.tolist(),mode.tolist(),err))
            tmp.replace(path)
        ar=np.loadtxt(path,delimiter=",",skiprows=1,ndmin=2)
        require(ar.shape==(n,10) and np.isfinite(ar).all() and np.array_equal(ar[:,0],data.anchors[:,1]),"Invalid cache "+k)
        results[k]=ar[:,2:].mean(axis=0).reshape(2,4)
        print("Evaluated",len(results),"/",len(old),k,flush=True)
    report(old,results,out)

def main():
    base=locate()
    raw=base/"hmm7/raw.pt"
    d=base/"hmm20_warm_v1"
    settings=read(base/"run_settings.json")
    ck=load(raw)
    cfg=ck["config"]
    meta=cfg["data"]
    args=SimpleNamespace(**{k:v for k,v in cfg.items() if k!="data"})
    require(all(settings.get(k)==v for k,v in cfg.items()) and ck["route_id"] is None,"Wrong plain ACT checkpoint")
    prepared=ROOT/"prepared_expanded"
    source=ROOT/"hmm7_expanded"
    route=digest(source/"hmm.json")
    require(read(source/"hmm.json")["data_catalog"]==act.load_catalog(prepared),"Mismatched HMM7 catalog")
    require(load(base/"hmm7/fine.pt")["route_id"]==route,"Changed HMM7")
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    info=read(d/"settings.json")
    require(info["raw_sha256"]==digest(raw) and info["lr"]==LR and info["epochs"]==EPOCHS and info["seed"]==args.seed,"D settings differ")
    require(info["route_id"]==digest(ROOT/"hmm20_full_expanded/hmm.json"),"Changed HMM20")
    old=baseline(d/"comparison_72.csv",meta)
    out=base/"controls_ef_72_v1"
    out.mkdir(exist_ok=True)
    print("Output",out,flush=True)
    p=out/"settings.json"
    record=dict(D=info,hmm7=route,device=device,act=digest(ROOT/"act.py"),comparison=digest(d/"comparison_72.csv"))
    if p.exists():
        require(read(p)==record,"Control run settings changed")
    else:
        tmp=p.with_suffix(".tmp")
        tmp.write_text(json.dumps(record,indent=2),encoding="utf-8")
        tmp.replace(p)
    episodes=[act.Episode(prepared,source,meta,r) for r in meta["episodes"]]
    norm=act.normalization(episodes)
    for k,(split,n,x) in old.items():
        ep=next(ep for ep in episodes if ep.key==k)
        require(len(range(0,len(ep.state),ep.stride))==n,"Test length mismatch "+k)
    models=[]
    choices=[]
    for name,mode in (("E_plain",None),("F_coarse",0),("F_fine",1)):
        epoch=fit(name,mode,episodes,norm,cfg,None if mode is None else route,args,device,out,ck["state_dict"])
        saved=load(out/(name+".pt"))
        model=act.ACT(args.chunk,len(meta["views"])).to(device)
        model.load_state_dict(saved["state_dict"])
        models.append(model.eval())
        choices.append(dict(policy=name,selected_epoch=epoch,dev_mae=saved["dev"]))
    for name in ("coarse","fine"):
        saved=load(d/(name+".pt"))
        choices.append(dict(policy="D_"+name,selected_epoch=saved["epoch"],dev_mae=saved["dev"]))
    table(out/"selected_epochs.csv",choices)
    evaluate(episodes,norm,args,device,out,old,models)

if __name__=="__main__":
    import act,torch
    main()
