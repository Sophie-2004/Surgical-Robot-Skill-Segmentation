"""Run next to act.py. Use the 72-demo plain ACT as initialization. No test-driven selection."""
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

def report(base,out):
    old = {(r["split"],r["episode"]):r for r in rows(base/"act_comparison.csv") if r["episode"]!="ALL"}
    groups = defaultdict(list)
    for split in ("test","test_fausto"):
        for r in rows(out/(split+"_summary.csv")):
            ep = r["episode"]
            if ep=="ALL":
                continue
            a = old.pop((split,ep))
            n = int(r["evaluated_frames"])
            if int(a["evaluated_frames"])!=n or abs(float(a["raw_act_normalized_mae"])-float(r["raw_normalized_mae"]))>1e-5:
                raise ValueError("Baseline mismatch: "+ep)
            for key in (split,ep.split("_")[0],ep):
                groups[key].append((n,a,r))
    if old:
        raise ValueError("Missing episodes")
    result=[]
    for key,g in groups.items():
        count=sum(n for n,a,r in g)
        line=dict(group=key,episodes=len(g),anchors=count)
        for m in ("normalized_mae","position_mm","rotation_deg","jaw_rad"):
            for label,col in (("raw","raw_act_"),("hmm7","hmm7_act_"),("hmm20","hmm20_act_"),("new","routed_")):
                line[label+"_"+m]=sum(n*float((r if label=="new" else a)[col+m]) for n,a,r in g)/count
        line["gain_vs_raw_pct"]=100*(1-line["new_normalized_mae"]/line["raw_normalized_mae"])
        line["wins_vs_raw"]=sum(float(r["routed_normalized_mae"])<float(a["raw_act_normalized_mae"])-1e-8 for n,a,r in g)
        result.append(line)
        if len(g)>1:
            print(key,"raw / original HMM20 / new",*[round(line[k+"_normalized_mae"],7) for k in ("raw","hmm20","new")])
    table(out/"comparison_72.csv",result)
    print("Saved",out/"comparison_72.csv")

def main():
    base=locate()
    out=base/"hmm20_warm_v1"
    out.mkdir(exist_ok=True)
    print("Output",out)
    settings=read(base/"run_settings.json")
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    raw=base/"hmm7/raw.pt"
    ck=load(raw)
    config=ck["config"]
    if any(settings.get(k)!=v for k,v in config.items()) or ck["route_id"] is not None:
        raise ValueError("Wrong raw checkpoint")
    prepared=ROOT/"prepared_expanded"
    source=ROOT/"hmm20_full_expanded"
    meta=config["data"]
    if act.load_catalog(prepared)!=read(source/"hmm.json")["data_catalog"]:
        raise ValueError("HMM and prepared catalog mismatch")
    route=hashlib.sha256((source/"hmm.json").read_bytes()).hexdigest()
    if load(base/"hmm20/fine.pt")["route_id"]!=route:
        raise ValueError("Original HMM20 route changed")
    info=dict(route_id=route,raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
              lr=LR,epochs=EPOCHS,device=device,seed=config["seed"],selection="state dev first-step MAE incl epoch 0")
    p=out/"settings.json"
    if p.exists() and read(p)!=info:
        raise ValueError("Existing warm run has different settings")
    p.write_text(json.dumps(info,indent=2),encoding="utf-8")
    args=SimpleNamespace(**{k:v for k,v in config.items() if k!="data"})
    args.raw=raw
    episodes=[act.Episode(prepared,source,meta,r) for r in meta["episodes"]]
    norm=act.normalization(episodes)
    selected=[fit(name,i,episodes,norm,config,route,args,device,out,ck["state_dict"]) for i,name in enumerate(("coarse","fine"))]
    print("Selected epochs coarse/fine",selected)
    for args.split in ("test","test_fausto"):
        act.evaluate(episodes,norm,config,route,args,device,out)
    report(base,out)

if __name__=="__main__":
    import act,torch,numpy as np
    main()
