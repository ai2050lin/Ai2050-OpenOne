"""Exploratory same-form-pair geometry vs causal rescue on exactly these species."""
from p4582_stats import *
def summary():
    ix=owner
    V=un(np.load(TEST/'v.npy'))[:,0]
    metrics={}
    for label,x in [('emb',un(np.load(ENTRY/'h0.npy'))),('h8',un(np.load(ENTRY/'h8.npy'))),('V',V),('pred',np.load(PRED/'roll_conditional.npy')[:,:1024]),('last',V[last])]:
        if label!='last':
            x=np.add.reduceat(x,np.r_[0,valid(rows).sum(1).cumsum()[:-1]],axis=0)/valid(rows).sum(1)[:,None]
        x=x.reshape(N,2,2,-1)
        # No within-genus statistics. Compare names centered against the complete matched panel by form.
        x=x-x[keep&paired].mean(0)
        x=x/np.linalg.norm(x,axis=-1,keepdims=True).clip(min=1.e-10)
        y=x[:,::-1,::-1]
        diff=(x*(y-y[np.arange(N)^1])).sum(-1).mean(2)
        hit=(diff>0)+.5*(diff==0)
        metrics[label]={}
        for name,sel in [('same',keep&paired&same),('other',keep&paired&~same),('both',keep&paired)]:
            metrics[label][name]=ratio(hit.mean(1),np.ones(N),sel)
    metrics['example']={}
    t=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    scores=np.load(TEST/'score.npy')
    for k in (2,3):
        sample=pl[k]
        ex=dict(info=sample,colors=scores[k*4:k*4+4].argmax(-1).tolist(),logits=scores[k*4:k*4+4].tolist())
        select=owner==4*k
        ex['tokens']=[t.decode([int(tok)])for tok in tokens[select]]
        ex['perPiece']=np.load(OUT/'errors.npy')[select].tolist()
        metrics['example'][sample['id']]=ex
        print(sample['names'],ex['tokens'],ex['colors'])
    save(OUT/'geometry.json',metrics)
    print([(k,round(m['same']['value'],3))for k,m in metrics.items()if k!='example'])
if __name__=='__main__':summary()
