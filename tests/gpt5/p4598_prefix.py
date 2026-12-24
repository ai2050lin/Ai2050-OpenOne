"""Distinguish repeated causal input prefixes from unseen token combinations."""
from p4598_score import *
def run(tag,saveout):
    checkseal();dr=D/tag/'local'
    if saveout:valid98(tag)
    panel=jsonread(D/'panel.json');rr=panel['rows'];cc=panel['main']
    old=panel96('dev')[0]
    training=[r['ids'][5:-7] for r in old]
    prefixes={tuple(p[:j+1])for p in training for j in range(len(p))}
    ix0={(j,v)for p in training for j,v in enumerate(p)}
    p1=np.array([tuple(q['token'][:j+1]) in prefixes for q in rr for j,v in enumerate(q['token'])])
    t1=np.array([(j,v) in ix0 for q in rr for j,v in enumerate(q['token'])])
    a,h=[np.array([x[k]for x in cc])for k in 'ab']
    x,y,starts,L=parts(rr,a,h)
    pos=np.arange(len(x))-np.repeat(starts[:-1],L)
    fam=np.array([rr[u]['family']for u in a])
    Y=raw(dr,20)@np.load(D97/'grad1/local/basis.npz')['active'][:,:64]
    pred=dict(np.load(D/'pred.npz'));pred.update(dict(np.load(D/'teacher.npz')))
    truth=Y[x].astype(float)-Y[y].astype(float)
    sq=mse(truth)
    masks={'all':pos>=0,'first':pos==0,'rest':pos>0,'last':pos==np.repeat(L,L)-1,'firstSeen':(pos==0)&p1[x]&p1[y],
           'firstNew':(pos==0)&~p1[x]&~p1[y],'firstOne':(pos==0)&(p1[x]!=p1[y]),'allNew':~p1[x]&~p1[y],
           'restNew':(pos>0)&~p1[x]&~p1[y],'restSameToken':(pos>0)&t1[x]&t1[y]&~p1[x]&~p1[y]}
    report={};g=Family(fam)
    def agg(z):return np.add.reduceat(z,starts[:-1])/L
    ref=g.avg(agg(sq))
    for k,v in masks.items():
        keep=agg(v.astype(float))>0
        if not keep.any():continue
        G=Family(fam[keep])
        base=agg(sq*v)
        if G.avg(base[keep])<1e-12:continue
        info=dict(count=int(v.sum()),pairs=int(keep.sum()),fam=G.n,energy=g.avg(base)/ref,models={})
        for name,z in pred.items():
            err=mse(truth-(z[x].astype(float)-z[y].astype(float)))
            damage=agg(err*v)
            info['models'][name]=dict(gain=reg(G,damage[keep],base[keep]),contribution=g.avg(base-damage)/ref)
        report[k]=info
        print(k,info['count'],info['fam'],round(info['energy'],4),np.round(info['models']['dynamic']['gain'],4),round(info['models']['dynamic']['contribution'],4))
    if saveout:save(D/'prefix.json',report)
    return report
if __name__=='__main__':run('test1',sys.argv[-1]=='final')
