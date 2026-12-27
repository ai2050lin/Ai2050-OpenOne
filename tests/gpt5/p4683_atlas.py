"""Observed paths, first-order differences and concurrent alternatives. No activation fitting."""
from p4683_panel import *
from p4680_metrics import endpoint,classes,Group,interval
import csv

def labels(rows):
    return np.array([r['group'] for r in rows]),*classes(rows)
def track(tag,legacy):
    d=(dev if legacy else B)/tag[0]
    n=1536 if legacy else 1728
    rows=read(dev/f'{tag}_test.json' if legacy else B/f'{tag}.json')['rows'][:n]
    ix=np.arange(n)
    group,s,t=labels(rows)
    z=np.load(d/'scores.npy')[:n]
    y=np.load(d/'arms.npz')
    keys=['joint','order'] if legacy else ['J','order','align','shift','allKV','tailKV','bodyKV']
    y={k:y[k][:n] for k in keys}
    arms={k:endpoint(y[k],s,t) for k in keys}
    base=endpoint(z,s,t)
    target=base['win']==s
    site=np.load(d/'site.npz')
    gate=site['gate'] if legacy else site['g0'][:,:64]
    up=site['up'] if legacy else site['u0'][:,:64]
    g=site['plusGate'] if legacy else site['plus1g'][:,:64]
    u=site['plusUp'] if legacy else site['plus1u'][:,:64]
    g,u,gate,up=[v[:n] for v in [g,u,gate,up]]
    delta=g*u-gate*up
    cancellation=1-abs(delta)/(abs((g-gate)*up)+abs((u-up)*gate)+abs((u-up)*(g-gate))+1e-20)
    fit=np.load(B/f'{tag}_fit.npz')
    assert np.array_equal(fit['sel'][0],np.load(dev/tag[0]/'site.npz')['ids'][0])
    forecast=np.load(d/'forecast20.npz')
    pred=forecast['joint'][:n,33:44] if legacy else forecast['role'][:,11:22]
    guess=endpoint(pred,s,t)
    h=np.load(d/'last.npy',mmap_mode='r')[:,:n]
    assert h.shape[0]==41
    rms=lambda v:np.sqrt(np.sum(v*v,axis=-1))
    report={}
    summary=[]
    for k in range(41):
        x=h[k].astype('d')
        role=x[ix^1]-x
        order=role[ix^2]
        a,b=rms(role),rms(order)
        summary.append([k,float(rms(x[ix^2]-x).mean()),float(a.mean()),float(rms(role-order).mean()),
            float(((role*order).sum(1)/(a*b).clip(1e-20)).mean()) if a.max()>0 else None])
    report['hs']=summary
    for order in (0,1):
        subset=(s!=t)&(ix//2%2==order)
        table={}
        for name,m in arms.items():
            valid=subset&target
            table[name]=dict(n=int(subset.sum()),baseWrong=int((subset&~target).sum()),win=int((valid&(m['win']==t)).sum()),
              blocked=int((valid&m['blocked']).sum()),notAbove=int((valid&(y[name][ix,t]<=y[name][ix,s])).sum()),
              margin=float(m['margin'][subset].mean()))
        report[str(order)]=table
    dest=B/(tag+('_legacy' if legacy else '_new'))
    with dest.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as file:
        w=csv.writer(file)
        w.writerow(['i','group','prompt','opposite','reorder','s','t','base','unit','plusDelta','avgCancel','jointPredM','jointPredThird']+
                 [f'{k}_{f}' for k in keys for f in ['m','win','third','blocked']])
        for i,r in enumerate(rows):
            w.writerow([i,r['group'],r['text'],i^1,i^2,colors[s[i]],colors[t[i]],colors[base['win'][i]],fit['sel'][0,0],delta[i,0],
              cancellation[i].mean(),guess['margin'][i],colors[guess['third'][i]]] +
              [v for m in arms.values() for v in [m['margin'][i],colors[m['win'][i]],colors[m['third'][i]],int(m['blocked'][i])]])
    report['example']=[]
    for i in range(4 if legacy else 8,8 if legacy else 12):
        report['example'].append(dict(i=i,text=rows[i]['text'],slot=rows[i]['slot'],last=len(rows[i]['ids'])-1,
             old=colors[s[i]],goal=colors[t[i]],winner=colors[base['win'][i]],flip=float(delta[i,0]),
             scores={k:[float(y[k][i,t[i]]),colors[np.argmax(np.where(np.arange(11)==t[i],-np.inf,y[k][i]))],float(m['margin'][i])] for k,m in arms.items()}))
    write(dest.with_suffix('.json'),report)
    print(tag,report['0']['order'],report['1']['order'])
if __name__=='__main__':
    for tag in models:track(tag,len(sys.argv)==1)
