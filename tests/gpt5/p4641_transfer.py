from p4641_score import *
from itertools import combinations
def main():
    check_write(Z,1<<26);rows,ix,d=truth()
    states=np.load(Z/'states.npz');z=states['full'];pred=np.load(Z/'forecast.npz')['full']
    pairs=np.load(M/'pairs.npz');keep=read(M/'challenge.json')['keep'];a,b=pairs['pp'][keep].T
    assert len(set(a)|set(b))==2*len(a)and pairs['clean'][keep].all()and pairs['tie'][keep].all()
    lookup={v:i for i,v in enumerate(ix)}
    def idx(h):return np.array([lookup[4*i]for i in h])
    a,b=idx(a),idx(b)
    ff=np.array([o['group']for o in rows]);gen=np.array([o['genus']for o in rows]);gold=np.array([o['gold']for o in rows])
    assert (gen[a]==gen[b]).all()and(gold[a]==gold[b]).all()
    good=(wins(d)[:,0]==gold).reshape(-1,4).all(1)
    p=good[a//4]&good[b//4]
    out=dict(n=len(a),families=len(set(ff[a])),qualified=int(p.sum()),eligibleFamilies=len(set(ff[a[p]])),matched={})
    # Fixed directed cross: scientific C -> alias D. Species differences cancel shared levels.
    def compare(x):
        u=x[a]-x[b];v=x[a+3]-x[b+3]
        align=(flat(u)*flat(v)).sum(1)
        return dict(positive=int(sum(align>0)),ci=ci34(ff[a],align),ok=align[p].tolist())
    for name,x in dict(state=z[ix],r64=z[ix,:64],natural=d[:,0],whole=d[:,1],end=d[:,2],rest=d[:,3],pred=pred[ix,0],predWhole=pred[ix,1]).items():out['matched'][name]=compare(x)
    # nearest neighbour is selected on compressed state only, no labels
    ids=np.arange(1,len(d),4);pair=np.array([(i,j)for i,j in combinations(ids,2)if gen[i]==gen[j]])
    labels=wins(d);flip=labels[:,1:]!=labels[:,:1]
    def near(h):
        i,j=pair.T;dist=np.sqrt(((h[i]-h[j])**2).sum(1))
        best={}
        for k in dist.argsort():
            for key in pair[k]:best.setdefault(key,k)
        nn=np.array(sorted(set(best.values())))
        def report(k):
            u,v=pair[k].T
            return dict(n=len(u),median=float(np.median(dist[k])),start=int(sum(labels[u,0]!=labels[v,0])),flipDisagree=(flip[u]!=flip[v]).sum(0).tolist(),sameStartFlip=((flip[u]!=flip[v])&(labels[u,:1]==labels[v,:1])).sum(0).tolist())
        examples=[]
        for k in dist.argsort():
            u,v=pair[k]
            if labels[u,0]==labels[v,0] and (flip[u]!=flip[v]).any():
                examples.append(dict(i=int(ix[u]),j=int(ix[v]),names=[rows[o]['name']for o in (u,v)],dist=float(dist[k]),ranks=int((dist<=dist[k]).sum()),labels=labels[[u,v]].tolist(),scores=d[[u,v]].tolist()))
                break
        return dict(all=report(np.arange(len(pair))),nn=report(nn),example=examples)
    out['neighbours']={str(j):near(z[ix,:j])for j in [16,64,256,804]}
    tr=read(Z/'fit1/audit.json')['ix']
    mu=states['mean'];b=states['decoder']
    _,sig,V=np.linalg.svd(z[tr]@b,full_matrices=False)
    compressed={'full':pred,'x14':np.load(Z/'forecast.npz')['x14'],'mean':np.load(Z/'forecast.npz')['mean']}
    for j in [1,2,4,8,16,24,30]:
        U=V[:j].T;code=z@(b@U)
        r,s0,e=(mu+code@U.T).reshape(len(z),3,11).transpose(1,0,2)
        compressed['reduced'+str(j)]=np.stack([r,s0,e,s0-e],1)
    assert abs(compressed['reduced30']-pred).max()<1e-7
    for k in [4,16,64,256]:compressed['r'+str(k)]=np.load(Z/'forecast.npz')['r'+str(k)]
    out['reduction']=evaluate(rows[1::2],ix[1::2],d[1::2],compressed,False)['models']
    write(Z/'transfer.json',out)
    print(out['matched'])
if __name__=='__main__':main()
