"""Block token-to-earlier-token attention inside each name, without changing positions or later attention."""
from p4556_base import *
ARM='F cut last rest prefix first second repairName repairSuffix repairLast'.split()
def edges(d):
    g=np.array([v['genus'] for v in d['subjects']])
    return np.column_stack(np.nonzero(g[:,None]==g[None,:]))
def origin(d):
    src=np.load(SRC55/'dose/local/field.npz')
    i=np.array([r['ids']for r in d['pairs'][:289]])
    return src,i
def check_scores(d,v):
    f,i=origin(d)
    a=v.reshape(-1,2,2,15)[i].transpose(0,2,3,1,4)
    require(np.array_equal(a,f['score'][-len(i):,...,0,:]),'previous prompt replay')
def maskset(t,k,base):
    q=t.arange(64,device='cuda')[None,None,:,None];key=q.transpose(2,3)
    lo=k[:,4,None,None,None];hi=k[:,5,None,None,None]
    inside=(q>=lo)&(q<=hi)
    earlier=inside&(key>=lo)&(key<q)
    other=inside&(key<lo)&(key>=lo-(q-lo))
    require(t.equal(earlier.sum(-1),other.sum(-1))and not other[...,0].any().item(),'prefix count')
    masks=[base]+[base&~v for v in [earlier,earlier&(q==hi),earlier&(q<hi),other]]
    return masks
def positions(t,k,w):
    col=t.arange(w,device='cuda')[None,:]
    return (col>=k[:,4:5])&(col<=k[:,5:6]),col==k[:,5:6],col>=k[:,6:7]
def summaries(t,blocks,idx,s,arms,pr):
    parts=[]
    for states,k,_,slots in blocks:
        name,last,_=slots;z=t.stack([states[i]for i in arms],0)
        x=z.float()
        term=x[:,t.arange(8,device='cuda'),k[:,5]]
        whole=(name[None,:,:,None]*x).sum(2)
        parts.append(t.stack([whole,term,whole-term],1))
    u=t.nn.functional.normalize(t.cat(parts,2),dim=-1)
    del parts
    # within genus normalized Gram matrices for uncentered and centered multi-candidate search
    h=u.reshape(len(arms),3,-1,4,5120)
    x,y=idx
    rows=[]
    for v in u.flatten(0,1):
        gram=(v@v.T).reshape(-1,4,len(v)//4,4).transpose(1,2)
        rows.append(gram[x,y])
    mat=t.stack(rows).reshape(len(arms),3,-1,4,4)
    s['gram'+str(pr)]=mat.cpu().numpy()
    if pr==16:
        z=h[:,0]
        pairs=t.tensor([r['ids']for r in data()['pairs']],device='cuda')
        diff=z[:,pairs[:,0]]-z[:,pairs[:,1]]
        cos=t.nn.functional.cosine_similarity(diff[:,:,::2],diff[:,:,1::2],dim=-1)
        s['sim']=cos.cpu().numpy()
def execute(p,d):
    mat=data();t,old,log=entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        init,m,rot=packed(t,net,old,mat['rows'])
        blocks=[[[x],k,maskset(t,k,m),positions(t,k,x.shape[1])]for x,k,_ in init];del init
        s=dict(edges=edges(mat));idx=t.tensor(s['edges'].T,device='cuda')
        log('prepared',1,41)
        summaries(t,blocks,idx,s,[0],0)
        for l in range(40):
            with net.block(l)as layer:
                for j,row in enumerate(blocks):
                    states,k,masks,slots=row
                    name,last,suffix=slots
                    if l==16:
                        states.extend([t.where(u[...,None],states[0],states[1]) for u in [name,suffix,last]])
                    active=5 if l<8 else 7 if l<16 else len(ARM)
                    out=[]
                    for a in range(active):
                        prev=(1 if a==5 else 0)if l==8 and a>=5 else 0 if l==0 else a
                        u=states[prev];x=pad(t,u)
                        mid=a if a<5 and l<16 else int(a==6 and l<16)
                        y=old.apply(layer,x,masks[mid],rot)
                        if j==0 and a==0:
                            q,key,v=net.qkv(layer,x,rot)
                            require(t.equal(finish(t,layer,x,masked_output(t,layer,q,key,v,m)),y),'native replay')
                        out.append(y[:,:u.shape[1]].contiguous())
                    row[0]=out
                if l+1 in (4,8,12,16,20,24,28,36):
                    summaries(t,blocks,idx,s,list(range(7)) if l==15 else [0],l+1)
                log('B'+str(l),l+1,41)
        b=t.arange(8,device='cuda')
        E=t.cat([t.stack([h[b,k[:,-1]]for h in states],1) for states,k,_,_ in blocks])
        s['score']=score56(t,net,E,log).reshape(-1,2,2,len(ARM),15)
        log('saving',41,41);np.savez(d/'field.npz',**s)
        check_scores(mat,s['score'][...,0,:])
        f,i=origin(mat);err=np.max(abs(s['sim'][0,:len(i)]-f['sim'][-len(i):,4]))
        require(err<2.e-5,'mean replay '+str(err))
        require(all(np.isfinite(x).all()for x in s.values()),'finite')
if __name__=='__main__':
    spec=dict(SPEC,cuda=True,arms=ARM,detail="F natural, cut all strictly earlier intra-name keys for each name query B0..15 and re-softmax, last only, rest excluding last, prefix control same number immediately before name never BOS, first B0..7, second B8..15. At hs16 restore natural name, suffix, or last alone in cut. No changes to original read masks on suffix, natural processing after B15. Rescue is oracle route diagnostic. 346 species x two names x two prefixes. Preserve all normalized within-genus Gram matrices at hs16, whole, terminal and preterminal. Old natural scores exact and paired whole name cosine within 2e-5 of FP32. Primary effects are matched within species and families. Name input already has lexical subwords. No count-as-dose claim.")
    gpu(protocol('internal',spec,['internal'],['material']),execute)
