"""Diagnostic transfer from isolated two-object discrimination to actual list selection."""
from p4553_base import *
from p4553_natural import LEVELS
from p4553_signal import sets53,tri
def run(d,store):
    docs=read(D/'natural/local/inputs.json');items=docs['test']
    s=np.load(D/'signal/local/selection.npz');gram=np.load(D/'natural/local/field.npz')['gram']
    ids=s['ids'];g=np.array([v['genus']for v in roster53()['bank']])
    q=s['D'];pick=score49(q)
    n=len(items);values=np.zeros((n,len(LEVELS),2,2))
    start=0
    for genus in sorted(set(g)):
        ix=np.flatnonzero(g==genus);w=len(ix)*6
        m=gram[:,:,start:start+w*w].reshape(len(LEVELS),2,w,w)
        start+=w*w;by={k:j for j,k in enumerate(ix)}
        for i in np.flatnonzero(g[ids[:,0]]==genus):
            a,b=[by[k]*6 for k in ids[i]]
            for r in [0,1]:
                # Both isolated-list-name and isolated-cue spans, never the actual list response.
                def rel(t):
                    return np.array([a+2*t,a+2*t+1,b+2*t,b+2*t+1])
                c,v=rel(2),rel(r)
                delta=m[...,c[:,None],v]
                z=np.array([1,1,-1,-1])*.5
                values[i,:,:,r]=z@delta@z
    sums=[];raw=[]
    mask0=np.array([v['plain'] and v['changed']for v in items])
    noStem=np.array([all(not tri(a.split()[-1])&tri(b.split()[-1])for a,b,c in v['names'])for v in items])
    same=np.array([v['same']for v in items])
    sets=[e for e in sets53(items)if e[0]['group']in ['all','changedSame','changedDiff','plain','listLength']]
    for tag,sub in [('plainSame',mask0&same),('strict',mask0&noStem),('strictSame',mask0&noStem&same)]:
        x=[items[i] for i in np.flatnonzero(sub)]
        if x:sets.append((dict(group=tag,**meta49(x)),sub,group49(x)))
    for tag,m,agg in sets:
        for r in range(2):
            obs=pick[m,r,0];ctrl=pick[m,r,1];v=q[m,r,0]
            entry=dict(**tag,reg=r)
            # Difference in list-conditional odds holding common-name targets fixed.
            ds=q[m,1,0]-q[m,0,0]
            t=dict(pair=obs,vsCtrl=obs-ctrl,slot=score49(s['slots'][m,r,:,:,0]).mean((1,2)),
                stable=(q[m,:,0]>0).all(1),stableAdv=(q[m,:,0]>0).all(1)*1.-(q[m,:,1]>0).all(1),flip=(s['top'][m,0]!=s['top'][m,1]).mean((1,2)))
            sums.append(summary49(entry,agg,t))
            for l in [0,12,20]:
                for k,part in enumerate(['mean','last']):
                    signal=values[m,LEVELS.index(l),k]
                    pred=signal[:,r];base=values[m,0,k,r]
                    align=score49(pred*v);baseOK=score49(base*v)
                    direction=score49((signal[:,1]-signal[:,0])*ds)
                    naive=score49((values[m,0,k,1]-values[m,0,k,0])*ds)
                    vals=dict(assign=score49(pred),agreement=align,gain=align-baseOK,vsAlwaysRight=align-obs,shift=direction,over0=direction-naive,
                        matchCtrl=score49(pred*q[m,r,1]))
                    raw.append(summary49(dict(**entry,layer=l,part=part),agg,vals))
    for key,rows in [('subgroup',sums),('transfer',raw)]:check41(d,key+'.csv',rows,store)
    pack(d,'contrast.npz',dict(values=values),store)
    print('items',len(raw))
if __name__=='__main__':
    calc(protocol('link',dict(SPEC53,posthoc='Predict D and its change from isolated mean-of-frames unit-vector pair contrast. Only raw input and hs12/20, no fitting. Compare predicting correct assignment every time and the input-only method. Plain common across both candidates and distinct epithets, same-color subsets. Same shift both register rows by construction. No claims of single-query retrieval for this offline two-subject observer.'),['signal','natural','link'],['signal','natural','material']),run)
