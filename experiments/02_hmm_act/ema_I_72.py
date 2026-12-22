"""Scheme K. Run next to audit_routes_72.py. Offline, NumPy only.
One EMA update per prediction anchor (not per original frame).
Selection uses pooled normalized first-step MAE, never test errors.
"""
from pathlib import Path
import csv, hashlib, json, sys, zipfile
import numpy as np

ROOT = Path(__file__).resolve().parent
GRID = dict(I=1., K1=.5, K2=.25, K3=.15, K4=.08, K5=.05, K6=.02)
JAW = [9, 19]
EXPECTED = {'dev':(4,13726), 'test':(11,49323), 'test_fausto':(21,84905)}
REFERENCE = {'test':(.0441996598,.0418975234), 'test_fausto':(.2337646429,.2336881817)}

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def load(folder, manifest, key):
    p = ROOT/'hmm20_full_expanded'/(key+'.npz')
    cache = folder/'cache'/(key+'.npz')
    require(cache.exists(), f'Missing {cache}. Restore the audit_routes_72.py cache.')
    require(digest(p)==manifest['routes'][key], 'Changed route: '+key)
    with np.load(cache) as a, np.load(p) as b:
        frames, y, mode = a['frames'], a['v'].astype(float), b['mode']
        require(frames.ndim==1 and len(frames)>0 and frames.dtype.kind in 'iu'
                and frames[0]>=0 and frames[-1]<len(mode)
                and np.all(frames[1:]>frames[:-1]), 'Invalid frames: '+key)
        s = mode[frames]
    require(y.shape==(len(s),4,20) and np.isfinite(y).all() and s.ndim==1
            and np.isin(s,[0,1]).all(), 'Invalid predictions/state: '+key)
    return y, s.astype(int)

def fit(y):
    # Same bounded L1 fit as calibrate_routes_72.py, all 20 coordinates.
    t, _, c, f = y.transpose(1,0,2)
    d = f-c
    use = np.abs(d)>1e-12
    if not use.any():
        return .5
    v = (t-c)[use]/d[use]
    weights = np.abs(d[use])
    order = np.argsort(v)
    idx = np.searchsorted(np.cumsum(weights[order]), weights.sum()/2)
    return float(np.clip(v[order[idx]],0,1))

def calibrate(dev):
    y,s = [np.concatenate(a) for a in zip(*dev.values())]
    require(set(s)=={0,1}, 'Missing state in development data')
    return fit(y), np.array([fit(y[s==k]) for k in (0,1)])

def ema(w, alpha):
    # Local accumulator: reset at each new demonstration.
    z = w.copy().astype(float)
    if alpha!=1:
        for i in range(1,len(z)):
            z[i] = alpha*w[i]+(1-alpha)*z[i-1]
    return z

def predict(y, s, fixed, weights, methods):
    _, e, c, f = y.transpose(1,0,2)
    for name in methods:
        if name=='E':
            yield name,e
            continue
        w = np.full(len(s),fixed) if name=='fixed_jaw_E' else ema(weights[s],GRID[name])
        a = c+w[:,None]*(f-c)
        a[:,JAW] = e[:,JAW]
        yield name,a

def metrics(a,t,s):
    # Switch = HMM state differs from preceding evaluated anchor.
    switch = np.r_[False, s[1:]!=s[:-1]]
    stable = np.r_[False, s[1:]==s[:-1]]
    err = np.abs(a-t).mean(axis=1)
    delta = np.diff(a,axis=0)
    step = np.abs(delta).mean(axis=1)
    step_err = np.abs(delta-np.diff(t,axis=0)).mean(axis=1)
    return {'mae':err, 'switch_mae':err[switch], 'stable_mae':err[stable],
            'switch_step':step[switch[1:]], 'switch_step_error':step_err[switch[1:]],
            'all_step_error':step_err, 'jaw_mae':np.abs(a[:,JAW]-t[:,JAW]).mean(axis=1)}

def mean(v):
    return float(v.mean()) if len(v) else ''

def summarize(split,key,method,items):
    merged = {k:np.concatenate([x[k] for x in items]) for k in items[0]}
    return dict(split=split,episode=key,method=method,alpha=GRID.get(method,''),
                anchors=len(merged['mae']),switches=len(merged['switch_mae']),
                **{k:mean(v) for k,v in merged.items()})

def main():
    paths = [p.parent for p in ROOT.glob('*/route_audit_72_v1/manifest.json')]
    if len(sys.argv)>1:
        paths = [Path(sys.argv[1]).resolve()]
    require(len(paths)==1, f'Expected one route_audit_72_v1 directory. Found {paths}. Pass its full path as argument.')
    folder = paths[0]
    m = read(folder/'manifest.json')
    config = folder.parent/'run_settings.json'
    require(digest(config)==m['settings'], 'Changed run_settings.json')
    rows = read(config)['data']['episodes']
    require(sum(r['split']=='train' for r in rows)==72,'Expected 72 training demos')
    def dataset(split):
        data = {r['key']:load(folder,m,r['key']) for r in rows if r['split']==split}
        n = len(data),sum(len(s) for y,s in data.values())
        require(n==EXPECTED[split], f'{split}: found {n}, expected {EXPECTED[split]}')
        return data

    print('Loading development cache:', folder,flush=True)
    dev = dataset('dev')
    fixed, weights = calibrate(dev)
    print('Expert 1 weights for states 0/1:',weights)
    errors = {k:[] for k in GRID}
    held = {k:[] for k in GRID}
    for key,(y,s) in dev.items():
        for name,a in predict(y,s,fixed,weights,GRID):
            errors[name].append(np.abs(a-y[:,0]).mean(axis=1))
        # Sensitivity check only: refit fusion weights leaving out one dev demo.
        fw,sw = calibrate({k:v for k,v in dev.items() if k!=key})
        for name,a in predict(y,s,fw,sw,GRID):
            held[name].append(np.abs(a-y[:,0]).mean(axis=1))
    scores = {k:mean(np.concatenate(v)) for k,v in errors.items()}
    best = min(list(GRID)[1:], key=scores.get)
    chosen = min(GRID,key=scores.get)
    grid = [dict(method=k,alpha=a,dev_mae=scores[k],
                 leave_one_demo_out_mae=mean(np.concatenate(held[k])),
                 best_ema=int(k==best),selected_including_I=int(k==chosen)) for k,a in GRID.items()]
    for r in grid:
        print('%s alpha=%.2f dev=%.9f'%(r['method'],r['alpha'],r['dev_mae']))
    print('Best EMA:',best,' Selected including I:',chosen,flush=True)
    summary,episodes,comparisons = [],[],[]
    methods = ['E','fixed_jaw_E','I',best]
    for split,ref in REFERENCE.items():
        data = dataset(split)
        totals = {k:[] for k in methods}
        for key,(y,s) in data.items():
            for name,a in predict(y,s,fixed,weights,methods):
                v = metrics(a,y[:,0],s)
                totals[name].append(v)
                episodes.append(summarize(split,key,name,[v]))
        group = {k:summarize(split,'ALL',k,v) for k,v in totals.items()}
        for k,value in zip(['E','I'],ref):
            require(abs(group[k]['mae']-value)<1e-6, f'{split} {k} baseline mismatch: {group[k]["mae"]} vs {value}. Check cache.')
        summary.extend(group.values())
        for base in methods[:-1]:
            b,x = group[base],group[best]
            wins = sum(mean(i['mae'])<mean(j['mae']) for i,j in zip(totals[best],totals[base]))
            comparisons.append(dict(split=split,ema=best,baseline=base,episodes=len(data),wins=wins,
                gain_pct=100*(1-x['mae']/b['mae']),mae_reduction=b['mae']-x['mae'],
                switch_mae_reduction=b['switch_mae']-x['switch_mae'] if x['switches'] else '',
                switch_step_error_reduction=b['switch_step_error']-x['switch_step_error'] if x['switches'] else ''))
        print(split,' '.join(f"{k}={r['mae']:.9f}" for k,r in group.items()),
              'vs I: %+.5f%%'%comparisons[-1]['gain_pct'],flush=True)
    out = folder/'ema_I_v1'
    out.mkdir(exist_ok=True)
    files = []
    for name,records in [('dev_grid',grid),('summary',summary),('episodes',episodes),('comparisons',comparisons)]:
        p = out/(name+'.csv')
        with p.open('w',encoding='utf-8-sig',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        files.append(p)
    p = out/'settings.json'
    p.write_text(json.dumps(dict(best_ema=best,selected_including_I=chosen,alpha=GRID[best],
        state_weights=weights.tolist(),fixed_weight=fixed,manifest_sha256=digest(folder/'manifest.json'),
        update='per anchor, reset each episode',selection='pooled dev MAE, fixed Scheme I weights',
        switch='change vs preceding anchor; first excluded',
        step='mean absolute change in normalized outputs',
        step_error='mean absolute difference between predicted and demonstrated changes'),indent=2),encoding='utf8')
    archive = out/'ema_I_72.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for path in files+[p]:
            z.write(path,path.name)
    print('Saved',archive)

if __name__=='__main__':
    main()
