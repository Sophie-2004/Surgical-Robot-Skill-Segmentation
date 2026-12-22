"""Offline: fit expert weights on dev only. Uses audit_routes_72.py cache."""
from pathlib import Path
import csv,json,hashlib,zipfile,sys
import numpy as np
from collections import defaultdict
root=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def load(r):
    key=r['key']
    p=root/'hmm20_full_expanded'/(key+'.npz')
    if hashlib.sha256(p.read_bytes()).hexdigest()!=manifest['routes'][key]:raise ValueError('Changed HMM '+key)
    with np.load(folder/'cache'/(key+'.npz')) as data,np.load(p) as route:
        y=data['v'].astype(float);s=route['mode'][data['frames']].astype(int)
    if y.shape!=(len(s),4,20) or not np.isfinite(y).all() or not np.isin(s,[0,1]).all(): raise ValueError(key)
    return y,s
def fit(y):
    # Exact bounded L1 minimizer of |truth - coarse - w*(fine-coarse)|.
    t,e,c,f=y.transpose(1,0,2)
    d=f-c; mask=np.abs(d)>1e-12
    if not mask.any():return .5
    v=(t-c)[mask]/d[mask];a=np.abs(d[mask]);i=np.argsort(v)
    return float(np.clip(v[i[np.searchsorted(np.cumsum(a[i]),a.sum()/2)]],0,1))
def train(y,s):
    w=fit(y)
    return [w]+[fit(y[s==i]) if (s==i).any() else w for i in (0,1)]
def write(name,items):
    p=out/(name+'.csv')
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=items[0].keys());writer.writeheader();writer.writerows(items)
    return p
def main():
    global folder,manifest,out
    paths=list(root.glob('*/route_audit_72_v1/manifest.json'))
    if len(sys.argv)>1:paths=[Path(sys.argv[1]).resolve()/'manifest.json']
    if len(paths)!=1:raise ValueError('Pass route_audit_72_v1 folder. Found '+str(paths))
    folder=paths[0].parent; manifest=read(paths[0]);out=folder/'calibration';out.mkdir(exist_ok=True)
    rows=read(folder.parent/'run_settings.json')['data']['episodes']
    dev={r['key']:load(r) for r in rows if r['split']=='dev'}
    if len(dev)<2:raise ValueError('Need dev episodes')
    folds=[]
    for skip in list(dev)+[None]:
        y,s=[np.concatenate(x) for x in zip(*(v for k,v in dev.items() if k!=skip))]
        w,w0,w1=train(y,s)
        folds.append(dict(excluded=skip or 'NONE',fixed=w,state0=w0,state1=w1,n0=int(sum(s==0)),n1=int(sum(s==1))))
    print('Fine weights from dev:',folds[-1])
    groups=defaultdict(list)
    for r in rows:
        if r['split'] not in ('test','test_fausto'):continue
        k=r['key'];y,s=load(r);t,e,c,f=y.transpose(1,0,2)
        pred={'E':e,'coarse':c,'fine':f,'D':np.where(s[:,None]==1,f,c),'fixed':c+w*(f-c),
              'calibrated':c+np.where(s[:,None]==1,w1,w0)*(f-c)}
        for m in ('fixed','calibrated'):
            a=pred[m].copy();a[:,[9,19]]=e[:,[9,19]];pred[m+'_jaw_E']=a
        parts=[ [0,1,2,10,11,12],[3,4,5,6,7,8,13,14,15,16,17,18],[9,19] ]
        err={m:np.stack([np.abs(a-t)[:,ix].sum(1)/20 for ix in parts],1) for m,a in pred.items()}
        for state in ('all',0,1):
            mask=np.ones(len(s),bool) if state=='all' else s==state
            if not mask.any():continue
            entry=(int(mask.sum()),{m:x[mask].mean(0) for m,x in err.items()})
            for group in (r['split'],k.split('_')[0],k):groups[group,state].append(entry)
    report=[]
    for g,n in [('test',49323),('test_fausto',84905)]:
        if sum(i for i,x in groups[g,'all'])!=n:raise ValueError('Incomplete '+g)
    for (g,state),items in groups.items():
        avg={m:np.average([x[m] for n,x in items],axis=0,weights=[n for n,x in items]) for m in items[0][1]}
        for m,v in avg.items():
            ref='fixed_jaw_E' if m.endswith('_jaw_E') else 'fixed'
            report.append(dict(group=g,state=state,method=m,anchors=sum(n for n,x in items),episodes=len(items),
              mae=v.sum(),pos_part=v[0],rot_part=v[1],jaw_part=v[2],reduction_vs_E=avg['E'].sum()-v.sum(),
              reduction_vs_matched_fixed=avg[ref].sum()-v.sum(),wins_vs_E=sum(x[m].sum()<x['E'].sum() for n,x in items)))
        if state=='all' and g in ('test','test_fausto','b4','b5'):print(g,' '.join(f'{m}={v.sum():.7f}' for m,v in avg.items()))
    archive=out/'calibration_72.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in [write('weights',folds),write('scores',report)]:z.write(p,p.name)
    print('Saved',archive)
if __name__=='__main__':main()
