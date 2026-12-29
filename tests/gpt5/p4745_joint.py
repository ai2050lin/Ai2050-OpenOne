"""Behavior intersection and cross-model comparison. No new weights fitted."""
from p4745_score import *
def joint():
    mats={k:np.load(R/k/'trace.npz')for k in MODELS}
    tests={};data={}
    for k in MODELS:
        doc=read(R/f'{k}.json');rows=doc['rows'];s=np.load(R/k/'scores.npz')
        m,good,full,label,gold=as_mask(rows,doc,s)
        tests[k]=m;data[k]=(s,good,full,label,gold)
    masks={key:np.logical_and.reduce([m[key]for m in tests.values()]) for key in tests['qwen']}
    keys=list(MODELS)
    # A pair of names must be correct across all three models.
    ok=np.logical_and.reduce([data[k][1]for k in MODELS])
    both=ok.reshape(-1,2).all(1).repeat(2)
    masks['both']=both&masks['main']
    masks['bothStress']=both&masks['stress']
    masks['freshBoth']=both&masks['fresh']
    out={}
    for key,m in masks.items():
        if not m.any():out[key]=None;continue
        z=dict(n=int(m.sum()),group=np.unique(np.where(m)[0]//8).tolist())
        for k,a in mats.items():
            s,good,full,lab,gold=data[k];x=center(s['logits'].astype(float));p=x.argmax(2)
            # Center remaining ten colors by their own mean after removing the reference label.
            partial=x.transpose(1,0,2).transpose(0,2,1)[np.arange(11)!=lab[:,None]].reshape(len(lab),10,-1).transpose(2,0,1)
            clean=center(partial)
            z[k]=dict(behavior=causal(p,good,lab,m),tokens=causal(s['tokens'][:,:,0],full,gold,m),
                      result=[a[j][m].mean()for j in ('name0','name8','name14','last14','entry','output','matched')],
                      minusGold=[advantage(clean,j)[m].mean()for j in (2,4,6)],
                      recovery=[(a['E'][j+1,m]-a['E'][j,m]).mean()/a['E'][0,m].mean()for j in [2,4,6]],
                      kl=s['kl'][:,m].astype(float).mean(1).tolist(),
                      bothRecovered=np.flatnonzero(m&good&(p[10]!=lab)&(p[11]==lab)&(p[12]!=lab)).tolist())
        for point in ['entry','output','matched']:
            v=np.stack([mats[k][point][m]for k in MODELS])
            z[point]=np.corrcoef(v).tolist() if m.sum()>8 and v.std(1).min()>0 else None
        out[key]=z
    write(R/'joint.json',out)
if __name__=='__main__':joint()
