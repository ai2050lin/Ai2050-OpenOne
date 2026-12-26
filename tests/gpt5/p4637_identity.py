from p4637_score import *
def lookup(d):
    ret={}
    for k in ['fit1','test1']:
        p=valid(k)
        a=[np.load(p/f,mmap_mode='c')for f in ['hs28.npy','grad.npy','y.npy','V.npy']]
        for j,i in enumerate(read(p/'audit.json')['ix']):ret[i]=(a[0][j],a[1][j],a[2][:,j],a[3][j])
    return ret
@t.no_grad()
def run(doc):
    rr=doc['rows'];pp=np.array(doc['pairs']);ix=pp.flatten();r=[rr[i]for i in ix];N=len(ix)
    ret=lookup(doc);x,last=inp(r);del x
    n=dev([o['n']for o in r]).long();g=np.load(I/'ghat.npy',mmap_mode='r')
    mask=t.arange(11,device='cuda')<n[:,None]
    d=-.75*dev(np.stack([ret[i][3]for i in ix]))[:,None]
    def pr(ids):return proj(d,dev(g[ids])*mask[:,None,:,None])
    S=pr(ix);mag=S.flatten(1).norm(dim=1)
    def match(a):
        ratio=mag/a.flatten(1).norm(dim=1).clamp_min(1.e-12)
        return a*ratio[:,None,None,None]
    vec=dict(zero=d*0,full=d,own=d-S,alias=d-match(pr(ix+1)),wrong=d-match(pr(pp[:,::-1].flatten()+1)),rot=d-S.roll(509,-1))
    err=max(float(abs((d-w).flatten(1).norm(dim=1)-mag).max())for w in list(vec.values())[2:]);assert err<.0001,err
    h=dev(np.stack([ret[i][0]for i in ix]))
    z=t.empty((N,len(vec),*h.shape[1:]),device=h.device)
    with s.layers(28)as ls:
        l=ls[0]
        for i in range(0,N,4):
            sl=slice(i,i+4)
            def hook(mod,args,out):
                return out+t.stack([restore(w[sl,0],n[sl])for w in vec.values()],1).flatten(0,1)
            handle=l.self_attn.v_proj.register_forward_hook(hook)
            try:z[sl]=s.block(l,h[sl].repeat_interleave(len(vec),0)).reshape_as(z[sl])
            finally:handle.remove()
    for j in range(29,40):
        s.fwd(z.flatten(0,1),j,40);s.log('alias B'+str(j),15+int((j-28)*7.5))
    y=s.score(z.flatten(0,1),last.repeat_interleave(len(vec)))[:,:11].reshape(N,len(vec),11).transpose(0,1).cpu().numpy()
    err0=float(abs(y[:2]-np.stack([ret[i][2]for i in ix],1)).max())
    assert err0<.002 and np.isfinite(y).all()
    np.save(s.out/'y.npy',y)
    f=np.array([rr[i]['group']for i in pp[:,0]]);gen=np.array([rr[i]['genus']for i in pp[:,0]])
    good=np.array([all(ret[i][2][0].argmax()==rr[i]['gold']for i in [a,a+1,b,b+1])for a,b in pp])
    C=TfidfVectorizer(analyzer='char',ngram_range=(2,4),use_idf=False).fit_transform([o['name']for o in rr]).toarray()
    L=np.array([o['n'] for o in rr])
    ties=(abs(contrast(C[pp],C[pp+1]))<1.e-10)&(abs(L[pp]-L[pp+1]).sum(1)==abs(L[pp]-L[pp[:,::-1]+1]).sum(1))
    e=(pair(y.astype(float)-y[0])**2).reshape(len(vec),len(pp),-1).mean(-1)
    sets={}
    for key,m in dict(all=good|~good,correct=good,held=np.array([not rr[i]['train'] for i in pp[:,0]]),ties=ties).items():
        gr=gen[m];fam=[f[m][gr==a][0]for a in sorted(set(gr))]
        if not fam:continue
        a=cluster(fam,cluster(gr,e.T[m]))
        gain=interval(a[:,4]-a[:,3],a[:,4],.05/3 if key=='all'else .05) if len(set(fam))>=2 else [1-a[:,3].mean()/a[:,4].mean(),None,None]
        sets[key]=dict(pairs=len(gr),genera=len(set(gr)),fam=len(set(fam)),gain=gain,rms=np.sqrt(a.mean(0)).tolist())
    write(s.out/'summary.json',dict(err=err,replay=err0,arms=list(vec),sets=sets))
if __name__=='__main__':launch(run)
