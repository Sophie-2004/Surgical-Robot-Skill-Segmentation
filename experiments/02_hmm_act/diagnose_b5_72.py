"""Run next to act.py after audit_routes_72.py and calibrate_routes_72.py."""
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict
import csv,json,zipfile,sys
import numpy as np
import act
from calibrate_routes_72 import fit
root=Path(__file__).resolve().parent
def main():
    paths=list(root.glob('*/route_audit_72_v1/manifest.json'))
    if len(sys.argv)>1:paths=[Path(sys.argv[1])/'manifest.json']
    if len(paths)!=1:raise ValueError('Specify route_audit_72_v1 directory')
    base=paths[0].parent
    rows=json.loads((base.parent/'run_settings.json').read_text(encoding='utf-8-sig'))['data']['episodes']
    def episode(r):
        with np.load(root/'prepared_expanded'/(r['key']+'.npz')) as x:
            return SimpleNamespace(split=r['split'],state=act.encode_pose(x['state']),action=act.encode_pose(x['action']))
    tr=[episode(r) for r in rows if r['split']=='train']
    if len(tr)!=72:raise ValueError('Expected 72 training episodes')
    norm=act.normalization(tr)
    lo,hi=np.percentile(np.concatenate([x.state for x in tr]),[.5,99.5],axis=0)
    del tr
    def cache(k):
        with np.load(base/'cache'/(k+'.npz')) as x: f=x['frames'];v=x['v']
        with np.load(root/'hmm20_full_expanded'/(k+'.npz')) as x:s=x['mode'][f].astype(int)
        return v,s,f
    dev=[cache(r['key']) for r in rows if r['split']=='dev']
    v,s=[np.concatenate(z) for z in list(zip(*dev))[:2]]
    blocks={'pos':act.POS,'rot':[i for i in range(20) if i not in act.POS+act.JAW],'jaw':act.JAW}
    weights=[]
    # Fit coarse vs fine, then mix their output with E. Same procedure for both controls.
    for name,ix in blocks.items():
        for state in [-1,0,1]:
            y=v[:, :, ix] if state==-1 else v[s==state][:,:,ix]
            w=fit(y.astype(float))
            t,e,c,h=y.transpose(1,0,2)
            b=fit(np.stack([t,e,e,c+w*(h-c)],1).astype(float))
            weights.append(dict(block=name,state=state,n=len(y),E=1-b,expert0=b*(1-w),expert1=b*w))
    report=defaultdict(list)
    for r in rows:
        if r['split'] not in ('dev','test','test_fausto'):continue
        k=r['key'];ep=episode(r);v,s,f=cache(k)
        t,e,c,h=v.transpose(1,0,2);x=ep.state[f]
        normalize=lambda y:(y-norm['a_mean'])/norm['a_scale']
        if not np.allclose(t,normalize(ep.action[f]),atol=1e-5):raise ValueError('Target mismatch '+k)
        preds={'E':e,'copy_state':normalize(x),'fixed':e.copy(),'dynamic':e.copy()}
        for row in weights:
            state=row['state'];ix=blocks[row['block']]
            mix=row['E']*e[:,ix]+row['expert0']*c[:,ix]+row['expert1']*h[:,ix]
            if state==-1:preds['fixed'][:,ix]=mix
            else:preds['dynamic'][np.ix_(s==state,ix)]=mix[s==state]
        stats={'state1_fraction':s.mean()}
        for b,ix in blocks.items():
            stats[b+'_outside_train_p005_p995']=((x[:,ix]<lo[ix])|(x[:,ix]>hi[ix])).mean()
        for m,y in preds.items():
            vals=act.errors(y,t,norm).mean(axis=0,dtype=float)
            stats.update(zip([m+'_'+u for u in ('mae','mm','deg','jaw_rad')],vals))
        for group in set([k,r['split'],k.split('_')[0]]):report[group].append((len(s),stats))
    result=[]
    for g,items in report.items():
        n=sum(l for l,a in items)
        row=dict(group=g,n=n,episodes=len(items))
        row.update({key:sum(l*a[key] for l,a in items)/n for key in items[0][1]})
        for m in ('E','fixed'):
            row['wins_vs_'+m]=sum(a['dynamic_mae']<a[m+'_mae'] for l,a in items)
        result.append(row)
        if g in ('test','test_fausto','b4','b5'):print(g,'MAE E/fixed/dynamic',*[round(row[m+'_mae'],7) for m in ('E','fixed','dynamic')])
    dest=base/'diagnostic_72.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in [('block_weights',weights),('diagnostic',result)]:
            p=base/(name+'.csv')
            with p.open('w',encoding='utf-8-sig',newline='') as handle:
                w=csv.DictWriter(handle,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
            z.write(p,p.name)
    print('Saved',dest)
if __name__=='__main__':main()
