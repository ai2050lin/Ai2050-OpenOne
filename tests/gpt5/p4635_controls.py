from p4635_score import *
def run():
    check_write(J,1<<30)
    doc=read(J/'design.json');rows=doc['rows'];lock=read(J/'lock.json');tr=lock['train'];ts=lock['test']
    rr=[rows[i]for i in ts];f=np.array([o['group']for o in rr]);id0=np.array([o['id']for o in rr])
    n=np.array([o['n']for o in rr]);gold=np.array([o['gold']for o in rr]);form=np.array([o['form']for o in rr])
    u=np.unique(id0)
    pre=np.load(done('grad2')/'score.npy').argmax(1)
    train=np.load(done('grad1')/'score.npy').argmax(1)
    maj=int(np.bincount(train).argmax())
    def metric(x,mask=None):
        if mask is None:mask=np.ones(len(id0),bool)
        m=np.unique(id0[mask])
        ff=[f[id0==v][0]for v in m]
        return dict(names=int(mask.sum()),target=len(m),family=len(set(ff)),CI=ci34(ff,[x[(id0==v)&mask].mean()for v in m]))
    a=flat(np.load(J/'grad2/grad.npy'));b=flat(np.load(J/'ghat.npy')[ts])
    c=a@b.T;own=np.diag(c)
    out=dict(own=metric(own),majority=maj,accuracy=metric(pre==gold),prior=metric(gold==maj),modelPrior=metric(pre==maj),macroPrior=1/len(set(gold)))
    for i in range(4):
        mask=(n[:,None]==n)&(id0[:,None]!=id0)
        if i>0:mask&=(form[:,None]==form)
        if i>1:mask&=(gold[:,None]==gold)
        if i>2:mask&=(f[:,None]==f)
        wrong=(c*mask).sum(1)/mask.sum(1).clip(1)
        valid=mask.any(1)
        out['match'+str(i)]=dict(sim=metric(own,valid),other=metric(wrong,valid),gain=metric(own-wrong,valid))
    feat=np.load(J/'forecast.npz');out['top']={}
    for k,v in feat.items():
        if v.ndim!=3:continue
        x=v[ts,0].argmax(1)
        out['top'][k]=dict(model=metric(x==pre),overMajority=metric((x==pre).astype(float)-(maj==pre)),facts=metric(x==gold),macro=float(np.mean([(x[gold==j]==j).mean()for j in set(gold)])),correct=int(sum(gold==x)))
    write(J/'controls.json',out)
if __name__=='__main__':run()
