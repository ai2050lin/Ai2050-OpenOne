"""Post hoc counterchecks: template-only baseline and signed within-frame deviations."""
from p4685_metrics import *
def analyze(tag):
    rows,arms,src,dst=load(tag)
    dev=read(B/f'{tag}_dev.json')
    with np.load(B/(tag[0]+'t')/'arms.npz')as z:d={k:v.astype(float)for k,v in z.items()}
    def target(z,s,g):
        m=lambda k: info(z[k],s,g)['margin']
        return np.stack([m('111')-m(key)for key in ('011','101','110')],1)
    y=target(arms,src,dst)[:1152]
    train=target(d,col(dev,'source'),col(dev,'goal'))
    # The first 7 id tokens (9 on GLM with its initial two tokens) end before the first ingredient.
    tokenizer=Tokenizer.from_file(str((Q if tag=='qwen'else G)/'tokenizer.json'))
    def key(r):
        desc,tail=r['text'].rsplit('\n',1)
        return (tuple(tokenizer.encode(desc.split(' of ')[0]).ids),tuple(tokenizer.encode(tail).ids),r['gap'])
    lut={}
    for i,r in enumerate(dev):lut.setdefault(key(r),[]).append(i)
    assert len(lut)==48 and set(map(len,lut.values()))=={16}
    med={k:np.median(train[ii],axis=0)for k,ii in lut.items()}
    template=np.stack([med[key(r)] for r in rows[:1152]])
    forecast=np.load(B/f'{tag}_pred.npz')
    pred=forecast['match'][:1152,:3]
    def byframe(u):
        out=u.copy()
        for k in lut:
            ix=keys[k]
            out[ix]-=out[ix].mean(0)
        return out
    keys={k:[] for k in lut}
    for i,r in enumerate(rows[:1152]):keys[key(r)].append(i)
    assert set(map(len,keys.values()))=={24}
    residuals=byframe(y)
    est=byframe(pred)
    out=dict(templateMAE=abs(y-template).mean(0).tolist(),
             templateAdvantage=ci(abs(y-pred)-abs(y-template)),
             withinFrameCorrelation=[float(np.corrcoef(a,b)[0,1])for a,b in zip(residuals.T,est.T)],
             withinFrameR2=(1-((residuals-est)**2).sum(0)/(residuals**2).sum(0)).tolist())
    # At identical projection onto N, what happens when adding a large orthogonal component?
    rows,z,src,dst=load(tag,True)
    p=src!=dst
    aa=info(z['a0_2'],src,dst)
    bb=info(z['a60_4'],src,dst)
    out.update(equalProjection=dict(changed=int((p&(aa['win']!=bb['win'])).sum()),
        lost=int((p&aa['hit']&~bb['hit']).sum()),gained=int((p&~aa['hit']&bb['hit']).sum()),
        absChange=ci(abs(aa['margin'][p]-bb['margin'][p]))))
    out['rescues']={}
    for k in ['a0_2','a0_4','a60_4','a90_4']:
        v=info(z[k],src,dst)
        originallyCorrect=z['base'].argmax(1)==src
        clean=originallyCorrect&originallyCorrect[np.arange(len(p))^2]&p
        out['rescues'][k]=dict(eligible=int(clean.sum()),recovered=int((clean&v['hit']).sum()))
    print(tag,out,flush=True)
    write(B/f'{tag}_diagnostic.json',out)
if __name__=='__main__':
    for tag in sys.argv[1:]:analyze(tag)
