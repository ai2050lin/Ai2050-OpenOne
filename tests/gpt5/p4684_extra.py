"""Descriptive controls added after seeing Qwen factorial. No parameter refitting."""
from p4684_panel import *
from p4680_metrics import Group,endpoint

def compare(tag):
    root=B/tag[0]
    rows=read(B/f'{tag}.json')
    s=np.array([r['source']for r in rows])
    t=np.array([r['goal']for r in rows])
    ix=np.arange(len(rows))
    arms={k:v.astype(float)for k,v in np.load(root/'arms.npz').items()}
    groups=np.array([r['group']for r in rows])
    g=Group(groups,groups<32)
    y={k:endpoint(a,s,t)for k,a in arms.items()}
    m={k:v['margin']for k,v in y.items()}
    ref={k:v['lead']for k,v in y.items()}
    def stats(d):
        out={}
        for name,delta in dict(H_A=d['1100']-d['0100']-d['1000']+d['0000'],
               H_Q=d['1001']-d['0001']-d['1000']+d['0000'],
               record_Q_given_H=d['1111']-d['1110']-d['1001']+d['1000'],
               H_record=d['1110']-d['1000']-d['0110']+d['0000'],
               H_record_Q=d['1111']-d['1110']-d['1001']-d['0111']+d['1000']+d['0110']+d['0001']-d['0000'],
               KV=d['1100']-d['K']-d['V']+d['1000']).items():
            out[name]=g.stat(delta)
        return out
    def route(grid):
        out=[]
        for k in ('0111','1001','1110'):
            diff=grid['1111']-grid[k]
            out.append(np.linalg.norm(diff-diff.mean(axis=1,keepdims=True),axis=1))
        return np.argmax(out,axis=0)
    dev=np.load(B/(tag[0]+'t')/'arms.npz')
    prior=int(np.argmax(np.bincount(route(dev)[:512])))
    actual=route(arms)
    forecast=np.load(B/f'{tag}_pred.npz')
    keys=[f'{i:04b}' for i in range(16)]
    guesses=dict(zip(keys,np.split(forecast['match'],16,axis=1)))
    predicted=route(guesses)
    full=endpoint(guesses['1111'],s,t)
    gain=m['1110']-m['1000']
    devrows=read(previous/f'{tag}_test.json')
    dsrc=np.array([r['source']for r in devrows])
    ddst=np.array([r['goal']for r in devrows])
    devm={k:endpoint(dev[k],dsrc,ddst)['margin'] for k in ('1110','1000')}
    devmed=np.median((devm['1110']-devm['1000'])[:512])
    est=endpoint(guesses['1110'],s,t)['margin']-endpoint(guesses['1000'],s,t)['margin']
    report=dict(prior=prior,med=float(devmed),comp=stats(m),fixed=stats(ref))
    equal=np.array([bool(r['spans']) and len(r['spans'][0])==len(r['spans'][1]) for r in rows])
    good=(y['0000']['win']==s)&(y['1111']['win']==t)
    for name,mask in dict(all=ix<512,frame0=(ix<512)&(ix//8%2==0),frame1=(ix<512)&(ix//8%2==1),
                          equal=(ix<512)&equal,strong=(ix<512)&good).items():
        group=Group(groups,mask)
        report[name]=dict(n=int(mask.sum()),route=group.stat(predicted==actual),baseline=group.stat(actual==prior),
                          diff=group.stat((predicted==actual)*1.-(actual==prior)),
                          gain=group.stat(gain),gainMAE=group.stat(abs(gain-est)),fixedMAE=group.stat(abs(gain-devmed)),
                          deltaMAE=group.stat(abs(gain-devmed)-abs(gain-est)),firstPositive=group.stat(gain>0),
                          winner=group.stat(full['win']==y['1111']['win']),third=group.stat(full['third']==y['1111']['third']),
                          hits=[int((mask&(m[k]>0)).sum())for k in ('1000','1100','1110','1111')])
    for window,sl in [('diff',slice(0,512)),('same',slice(512,704))]:
        sites=np.load(root/'units.npz')
        recovery=[]
        for layer in range(28,36):
            def site(key):return sites[key+'_'+str(layer)][sl].astype(float)
            target=site('1111')
            den=np.sum((target-site('0000'))**2)
            recovery.append([1-np.sum((target-site(key))**2)/den for key in ['1000','1110','1001']])
        report[window]=recovery
    write(B/f'{tag}_extra.json',report)
    print(tag,prior,report['all'],report['comp'])
for tag in sys.argv[1:] or models:compare(tag)
