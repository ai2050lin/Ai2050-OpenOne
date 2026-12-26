from p4643_fit import *
from p4642_extra import locate
def match(rr,te,sel):
    def rank(i,j):
        def layout(z):
            a=rr[z][s.tag]
            return a['end']-a['start'],a['end']-1-sel[z]
        l,p=layout(i);r,q=layout(j)
        return abs(l-r)+abs(p-q),abs(p-q),j
    pairs=[]
    for i in te:
        pool=[j for j in te if j%2!=i%2 and rr[j]['id']!=rr[i]['id'] and rr[j]['genus']==rr[i]['genus']]
        for same in [True,False]:
            cand=[j for j in pool if (rr[j]['gold']==rr[i]['gold'])==same]
            if cand:pairs.append([i,min(cand,key=lambda j:rank(i^1,j)),int(same)])
    return np.array(pairs)
@t.no_grad()
def run(rr):
    info=read(valid42(s.tag[0]+'map1')/'index.json')
    te=np.array(info['test']);tr=np.array(info['train']);assert np.all(np.diff(tr)>0)
    assert all(not {rr[i][k]for i in tr}&{rr[i][k]for i in te}for k in ['group','genus','name','id'])
    raw,m=design(rr);x,last=inp(raw);feat={}
    ii,jj=pieces(rr,s.tag);idx=np.arange(len(rr))
    start,end=np.array([[u[s.tag][k]for u in rr]for k in ['start','end']])
    for j in range(20):
        if j in (0,8,14):feat['h'+str(j)]=(x[ii,jj],s.pool(x,m[:,1]!=0),x[idx,end-1],x[idx,last])
        s.fwd(x,j,32);s.log('prefix B'+str(j),2+j)
    if s.tag=='qwen':pick=locate(rr,x,last,m,tr)
    else:
        a=valid42('gextra1')
        for name in ['choice.json','derivatives.npy']:(s.out/name).write_bytes((a/name).read_bytes())
        pick=read(a/'choice.json')['pick']
    assert set(read(s.out/'choice.json')['sl'])<=set(tr)
    for j in range(20,pick):
        s.fwd(x,j,32);s.log('to B'+str(j),50+(j-20)//3)
    x=x.cpu();err=[]
    def forward(group,lo,hi,donors=None,sel=None):
        u=np.isin(ii,group)
        rec=np.r_[group,ii[u]];pos=np.r_[np.full(len(group),-1),jj[u]]
        base=len(rec)
        if donors is not None:
            # repeated receiving positions with self / true / matched wrong donor
            i,j,_=donors.T
            rec=np.r_[rec,np.repeat(i,3)];pos=np.r_[pos,np.repeat(sel[i],3)]
            src=np.stack([i,i^1,j],1).ravel()
            with s.layers(pick)as ls:
                l=ls[0];v=t.cat([l.self_attn.v_proj(l.input_layernorm(x[h,sel[h]].cuda()))for h in np.array_split(idx,16)])
                scale=v[rec[base:]].norm(dim=1)/v[src].norm(dim=1)
                payload=v[src]*scale[:,None]
                np.save(s.out/'scale.npy',scale.cpu().numpy())
        out=[]
        for left in range(0,len(rec),6200):
            ix=rec[left:left+6200];y=x[ix].cuda()
            with s.layers(pick)as ls:
                l=ls[0]
                for a in range(0,len(ix),32):
                    h=y[a:a+32];i=left+a;b=i+len(h)
                    def hook(mod,args,v):
                        sub=pos[i:b];k=np.where(sub>=0)[0]
                        v[k,sub[k]]=0.
                        if b>base:
                            q=max(base,i)
                            v[np.arange(q-i,b-i),pos[q:b]]=payload[q-base:b-base]
                        return v
                    if not i:ref=s.block(l,h)
                    handle=l.self_attn.v_proj.register_forward_hook(hook)
                    try:h.copy_(s.block(l,h))
                    finally:handle.remove()
                    if not i:err.append(float((h-ref).abs().max()))
            for j in range(pick+1,40):
                s.fwd(y,j,40)
                if (j-pick)%3==1:s.log('pass '+str(left)+' B'+str(j),lo+int((hi-lo)*(left+len(ix)*(j-pick)/(40-pick))/len(rec)))
            out.append(s.score(y,last[ix]).cpu().numpy())
            del y,h
        z=np.concatenate(out);assert np.isfinite(z).all()
        if donors is not None:np.save(s.out/'rescue.npy',z[base:].reshape(-1,3,11))
        return z[:base]
    y=forward(tr,56,65);np.save(s.out/'fit.npy',y)
    assert max(err)<.002
    sel=fit43([o['name']for o in rr],[u['ids']for u in raw],start,end,feat,tr,y,ii,jj)
    feat.clear();s.log('sealed',70)
    donors=match(rr,te,sel)
    np.savez(s.out/'design.npz',train=tr,test=te,ii=ii,jj=jj,sel=sel,donors=donors)
    write(s.out/'open.json',dict(time=time.time(),design=sha(s.out/'design.npz'),lock=sha(s.out/'lock.json')))
    z=forward(te,71,99,donors,sel)
    np.save(s.out/'test.npy',z)
    err.append(float(abs(z[:len(te)]-np.load(A/(s.tag[0]+'map1')/'y.npy')[:,0]).max()))
    err.append(float(abs(z[:len(te)][np.searchsorted(te,donors[:,0])]-np.load(s.out/'rescue.npy')[:,0]).max()))
    print(err);write(s.out/'checks.json',err);assert max(err)<.002
if __name__=='__main__':launch43(run)
