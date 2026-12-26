"""Secondary contrasts, removing the contender-softmax contribution and pairing same-colour controls."""
from p4651_transfer import ci
from p4651_audit import *
def contrasts(tag,prefix):
    p=L/tag
    W=np.load(p/(prefix+'steps.npz'));tgt=W['targets']
    Y=np.load(p/(prefix+'scores.npz'))['scores'].astype(float)
    n=len(tgt); idx=np.arange(n)
    rows=read(L/('qwen.json' if tag[0]=='q' else 'glm.json'))
    a=rows[:64] if prefix=='plant' else rows[64:]
    def boot(x):
        if n==64:return ci(x)
        v=np.array([o['cluster']for o in a])
        x=np.array([x[v==g].mean() for g in np.unique(v)])
        z=np.random.default_rng(4651).choice(x,size=(5000,len(x))).mean(1)
        return np.round([x.mean(),*np.quantile(z,[.025,.975])],6).tolist()
    # fixed linear readout of target minus average rival. All 11 group scores already include within-colour pooling.
    linear=(np.stack([v[idx,:,tgt] for v in Y])-Y.mean(-1))*1.1
    assert linear.shape==Y.shape[:-1]
    raw=np.array([f(y,tgt)for y in Y])
    out={}
    for label,h in [('f',raw),('linear',linear)]:
        v=dict(zip(W['names'],h-h[0]))
        v['I']=v['joint']-v['Ej']-v['Wj']
        v['Ihalf']=v['halfJ']-v['halfE']-v['halfW']
        v['Iind']=v['ind']-v['Es']-v['Ws']
        v['adapt']=v['joint']-v['ind']
        v['eqAdapt']=v['eqJ']-v['eqInd']
        out[label]={}
        for name,d in v.items():
            x=dict(d=[boot(z) for z in d.T],absI=boot(abs(d[:,0])),teachLessOther=boot(d[:,0]-d[:,4]),rewriteLessOther=boot(d[:,1]-d[:,4]),teachLessPart=boot(d[:,0]-d[:,3]))
            if n==64:x.update(aliasLessOther=boot(d[:,2]-d[:,5]))
            out[label][name]=x
    if n==64:
        target=Y.argmax(-1)==tgt[None,:,None]
        names=list(W['names'])
        choices={}
        for j,k in [('eqJ','eqInd'),('joint','ind'),('eqJ','eqE'),('eqJ','eqW')]:
            r=names.index(j);s=names.index(k);same=target[r,:,0]&target[s,:,0]
            changes=Y.argmax(-1)!=Y[0].argmax(-1)
            choices[j+'-'+k]=dict(n=int(same.sum()),cases=int(len(set(a[i]['cluster']for i in idx[same]))),
                damage=[int(changes[h,same,3:].any(1).sum())for h in [r,s]],alias=[int(target[h,same,2].sum())for h in [r,s]])
        out['sameWin']=choices
    write(L/(tag+'_'+prefix+'_function.json'),out)
if __name__=='__main__':
    for tag in sys.argv[1:]:
        for pre in ['plant','part']:
            if (L/tag/(pre+'scores.npz')).exists():contrasts(tag,pre)
