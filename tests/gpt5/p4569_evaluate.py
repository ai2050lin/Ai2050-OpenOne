"""Gate specificity estimates. Compare matched tests against E in both directions."""
from p4569_analyze import *
from p4569_transfer import TAGS
from functools import lru_cache
def evaluate(tag):
    folder=U/tag/'local'
    dst=U/'specificity'
    check_write(U,16*2**20)
    idx=jsonread(folder/'index.json')
    need(idx['state']=='completed','run')
    for f,h in idx['files'].items():check(folder/f,h)
    z=np.load(folder/'field.npz')
    vals=z['score'][:,:,:11].astype(float)
    need(np.array_equal(vals[:,:3],np.load(src/'score.npy')[:,[0,1,3],:11]),'natural')
    pred=vals.argmax(2)
    pred[(vals==vals.max(2,keepdims=True)).sum(2)>1]=-1
    v=vals-vals.mean(2,keepdims=True)
    error=((v-v[:,:1])**2).sum(2).reshape(334,4,-1)
    hit=pred.reshape(334,4,-1)==gold[:,None,None]
    gate=z['dose'].astype(float)
    aligned=np.abs(gate[:,:,1:]-gate[:,:,:1])<=.03*gate[:,:,:1]
    eligible=aligned.all((0,2)).reshape(334,4).all(1)&k['ok']
    donor=z['donors']
    ii=np.arange(1336)
    need(np.array_equal(donor[:,3],ii^2) and np.array_equal(donor[:,0],ii^1),'donor keys')
    need(np.array_equal(donor[:,4]//4,k['wrong'][ii//4]),'wrong control')
    states=np.load(folder/'arms.npy',mmap_mode='r')
    gallery=np.load(src/'arms.npy',mmap_mode='r')[:,0]
    retrieve=np.stack([score(states[:,j],gallery)[0]for j in range(9)],-1)
    rows=[]
    for group,mask in [('matched',eligible),('strict',eligible&strict),('raw',k['ok'])]:
        if not mask.any():continue
        ids=np.flatnonzero(mask)
        avg,draw=weights(tuple(ids))
        for name,sl in [('both',slice(None)),('taxon',slice(0,2)),('alternate',slice(2,4))]:
            def agg(arr):
                x=arr[ids,sl].mean(1)
                return avg@x,draw@x
            def report(key,arr,base=None):
                val,boots=agg(arr)
                if base is not None:
                    den,d=agg(base)
                    need(den>0 and d.min()>0,'denominator')
                    val/=den;boots/=d
                lo,hi=np.quantile(boots,[.025,.975])
                return dict(group=group,n=len(ids),families=len(set(family[ids])),form=name,arm=key,G=val,lo=lo,hi=hi)
            for j,key in enumerate(TAGS):
                rec=report(key,error[:,:,1]-error[:,:,j],error[:,:,1])
                rows.append(dict(**rec,correct=int(hit[ids,sl,j].sum()),total=hit[ids,sl,j].size,
                    retrieval=agg(retrieve[:,:,j])[0]))
            for j,h in [(3,4),(6,7),(2,5)]:
                rec=report(TAGS[j]+'Adv',error[:,:,h]-error[:,:,j],error[:,:,1])
                rows.append(dict(**rec,correct=int(hit[ids,sl,j].sum()-hit[ids,sl,h].sum()),total=hit[ids,sl,j].size,
                    retrieval=agg(retrieve[:,:,j]-retrieve[:,:,h])[0]))
    dst.mkdir()
    with (dst/'transfer.csv').open('w',newline='',encoding='utf8')as f:
        c=csv.DictWriter(f,fieldnames=rows[0]);c.writeheader();c.writerows(rows)
    brief=dict(script=sha(Path(__file__)),source=sha(folder/'index.json'),analysis=sha(Path(__file__).with_name('p4569_analyze.py')),
        result=sha(dst/'transfer.csv'),eligible=int(eligible.sum()),matched=int(k['ok'].sum()),strict=int((eligible&strict).sum()),
        count=[int(h)for h in hit.sum((0,1))])
    save(dst/'index.json',brief)
    print(brief)
if __name__=='__main__':evaluate(sys.argv[-1])
