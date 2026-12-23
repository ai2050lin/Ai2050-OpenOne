"""Pair assignment with same genus and same hue, changed form and cue, fixed natural gallery."""
from p4561_impact import *
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(min=1.e-13)
def run(d,store):
    a,k,u,v,new,masks=who();s=k['strict'];arms=armnames('heads')
    items=[a[j]for j in u];_,rows,ix=bank()
    groups=dict(strict=s[u]&s[v],plain=masks['plain'],equal=masks['plain']&np.isin(np.arange(len(u)),p60.field('edge')['use']),perfect=masks['perfect'])
    require([b.sum()for b in groups.values()]==[60,351,31,853],'scopes')
    length=np.array([v['pos'][6]-18 for v in rows],float).reshape(334,4)
    vals={};rowsout=[];paths=[]
    def margins(x):
        # Positive iff total cosine to the correct two frozen candidates beats swapped assignment.
        result=np.zeros((x.shape[2],len(u),4))
        for j in range(4):
            g=x[:,j^3,0]
            for w in range(len(result)):
                q=x[:,j,w]
                result[w,:,j]=np.einsum('ij,ij->i',q[u]-q[v],g[u]-g[v])
        return result
    def hit(z):return (.5+.5*np.sign(np.where(abs(z)<1.e-7,0,z))).mean(-1)
    base=(length[u]-length[v]);control=hit(base*base[:,[3,2,1,0]])
    start=np.load(SRC59/'retest/local/names0.npy',mmap_mode='r')[ix].reshape(334,4,1,5120)
    e=margins(unit(start.astype(float)));vals['emb']=e;emb=hit(e)[0]
    for l in [4,8,12,16,20]:
        z=np.load(D/'heads/local'/('pool'+str(l)+'.npy'),mmap_mode='r').reshape(334,4,len(arms),5120)
        # Normalize each arm in small chunks and retain clean destination.
        G=unit(z[:,:,0].astype(float));value=[]
        for ci in range(len(arms)):
            Q=unit(z[:,:,ci].astype(float))
            value.append(margins(np.stack([G,Q],2))[1])
        val=np.stack(value);vals['m'+str(l)]=val;rate=hit(val)
        for label,mask in groups.items():
            for meta,i,agg in records(items,mask):
                base=dict(**meta,sample=label,layer=l)
                for ci,key in enumerate(arms):
                    x=rate[ci,i]
                    rowsout.append(add(dict(**base,arm=key),agg,dict(hit=x,chance=x-.5,length=control[i],embedding=emb[i],vsEmb=x-emb[i],vsLen=x-control[i],
                        margin=val[ci,i].mean(-1),all4=(val[ci,i]>1.e-7).all(1).astype(float)),{}))
                for b,off,item,cut,save in plans():
                    x=rate[:,i];ci=arms.index(cut);si=arms.index(save)
                    paths.append(add(dict(**base,block=b,unit=item),agg,dict(damage=x[0]-x[ci],rescue=x[si]-x[off],
                        overCut=x[arms.index('cut'+b+'_ctrl')]-x[ci],overSave=x[si]-x[arms.index('save'+b+'_ctrl')]),{}))
        print(now(),'assignment',l,flush=True)
    pack(d,'field.npz',vals,store);report(d,store,dict(paths=paths,assignment=rowsout))
if __name__=='__main__':
    calc(protocol('binding',dict(SPEC,method='Secondary follow-up. Compare true vs swapped two-by-two assignment to safe F gallery across both name and focus, normalized name sums, ties 1e-7 split. Cross difference cancels all query-only and destination-only biases. Primary 60 pairs where both satisfy strict; 351 F-perfect plain and 31 both forms length matched plain as checks. Require paired lower bounds vs 1/2, length product and static embedding at both 16/20 before interpreting drops/saves as identity evidence. Conditional matching with known candidates, no autonomous retrieval claim.'),['binding','impact','heads'],['heads','identity']),run)
