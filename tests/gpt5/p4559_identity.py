"""Cross-register, opposite-focus pairing and multi-candidate retrieval; actual alternative names may be historical."""
from p4559_readout import *
def run(d,store):
    sub,r,z,top,free=loadpanel();title,a,idx,truth=next(panels(sub))
    q=field('readout','pairs');u,v=q['u'],q['v'];plain=q['plain']
    require(np.array_equal(idx,q['idx']),'order')
    groups=np.array([b['genus']+str(b['gold'])for b in a])
    edges=np.stack(np.where(groups[:,None]==groups[None,:]),1)
    sp=lambda i,f:set(r[int(idx[i,f,0])]['ids'][18:-7])
    lens=np.array([[len(r[int(t)]['ids'])-25 for t in ix[:,0]] for ix in idx])
    def fine(i,j):return not(sp(i,0)&sp(j,1)or tri(a[i]['names'][0])&tri(a[j]['names'][1]))
    strict=np.array([all(fine(i,j)and fine(j,i)for j in np.flatnonzero(groups==g))for i,g in enumerate(groups)])
    exact=(lens[u]==lens[v]).all(1);length=np.zeros((len(a),2));chance=np.zeros(len(a))
    for name in np.unique(groups):
        b=np.flatnonzero(groups==name)
        if len(b)<4:continue
        chance[b]=1/len(b)
        for form in range(2):
            cost=np.abs(lens[b,form,None]-lens[b,1-form][None,:])
            best=cost==cost.min(1,keepdims=True)
            length[b,form]=best.diagonal()/best.sum(1)
    require(((chance>0).sum(),(strict&(chance>0)).sum())==(179,42),'eligible')
    perfect=(top[idx,0]==truth[:,None,None]).all((1,2))
    pred={};hits={};record=dict(chance=chance,length=length,strict=strict,perfect=perfect,exact=exact,lens=lens)
    for l in [0,8,12,16,20]:
        arr=np.load(D/'retest/local'/('names'+str(l)+'.npy'),mmap_mode='r')
        require(np.isfinite(arr).all(),'states')
        for j,key in enumerate(['F','E'] if l else ['B']):
            x=arr[idx,j].transpose(0,2,1,3).reshape(len(a),4,5120).astype(float)
            x/=np.linalg.norm(x,axis=-1,keepdims=True)
            if not l:require(np.array_equal(x[:,:2],x[:,2:]),'causality')
            # Same norm for mean and sum after unit scaling. Keep a common roster for all arms.
            y=x.reshape(-1,5120);gram=(y@y.T).reshape(len(a),4,len(a),4).transpose(0,2,1,3)
            m,h,b=calculate(gram[tuple(edges.T)],edges,np.stack([u,v],1),groups)
            require(np.array_equal(chance,b),'chance')
            angles=m[:,[0,1],[1,0]]
            label=key+str(l);pred[label]=score49(angles).mean(1)
            hits[label]=h.mean((2,3));record[label+'cos']=angles;record[label+'top']=h
    pair=[];multi=[]
    for tag,w in pred.items():
        f=tag.replace('E','F');e=tag.replace('F','E')
        vals=record[tag+'cos']
        for sample,mask in [('all',np.ones(len(u),bool)),('plain',plain),('equal',exact),('equalPlain',exact&plain),('Fperfect',perfect[u]&perfect[v])]:
            for meta,i,agg in bygroup([a[j]for j in u],mask):
                pair.append(add(dict(**meta,tag=tag,sample=sample),agg,dict(hit=w[i],cos=vals[i].mean(1),
                    both=(vals[i]>0).all(1),vsEmb=(w-pred['B0'])[i],FoverE=(pred[f]-pred[e])[i]),{}))
        for sample,mask in [('all',chance>0),('strict',(chance>0)&strict),('Fperfect',(chance>0)&perfect),('other',(chance>0)&~perfect)]:
            for meta,i,agg in bygroup(a,mask):
                for c,unit in enumerate(['native','centered']):
                    y=hits[tag][i,c]
                    multi.append(add(dict(**meta,tag=tag,sample=sample,unit=unit),agg,dict(hit=y,chance=chance[i],length=length[i].mean(1),
                        above=y-chance[i],vsLength=y-length[i].mean(1),vsEmb=y-hits['B0'][i,c],FoverE=(hits[f]-hits[e])[i,c],
                        perfect=(record[tag+'top'][i,c]==1).all((1,2))),{}))
    check41(d,'multi.csv',multi,store);check41(d,'pair.csv',pair,store)
    pack(d,'lookup.npz',record,store)
if __name__=='__main__':
    spec=dict(SPEC,scope='Prior4 panel: both directions and both prefixes. Genus+color candidate set size >=4. Compare unit native and externally centered (transductive) with random, closest name length and embedding. Strict if no BPE or normalized trigram across either register of the query versus any opposite candidate. Require positive lower relative to all baselines and F-E at hs16,20 in strict. All pairs, both-length ties and lexical exclusions, power limits, no pooling across endpoints. Fperfect measured after exposure descriptive; full distractor set retained.')
    calc(protocol('identity',spec,['readout','middle','retest','identity'],['readout','retest']),run)
