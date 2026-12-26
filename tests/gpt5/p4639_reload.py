from p4639_path import *
def materials(doc,pp):
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'));enc=lambda w:tok.encode(w).ids
    rows=doc['rows'];rr=[];by={};idx=[]
    templates=[('Species record\n','\nTypical bloom colour is'),('Species record\n','\nBloom colour is typically'),('Plant record\n','\nFlower color usually is'),('Species record\n','\nTypical flower colour:'),('Botanic note\n','\nThe blossom color is'),('Species record\n','\nThe typical bloom colour is'),('Species record\n','\nPetal colour is usually'),('Plant form\n','\nLeaf color:'),('Plant form\n','\nLeaf arrangement:')]
    def reg(i,f):
        a=rows[i]['name'];u,v=templates[f];text=u+a+v
        if text not in by:
            assert enc(text)==enc(u)+enc(a)+enc(v)and len(enc(text))<=22
            by[text]=len(rr);rr.append(dict(ids=enc(text),text=text,i=i,f=f))
        return by[text]
    for a,b,e in pp:
        idx.append([reg(i,f)for f in range(9)for i in [a,a+1,b,b+1]]+[reg(e,0),reg(e,1)])
    return rr,idx
@t.no_grad()
def run(rr0):
    doc=read(L/'design.json')
    f=valid39('probe1');p=read(f/'info.json')
    for k,v in read(M/'pathlock.json')['files'].items():assert sha(ROOT/k)==v
    assert p['panel']==rows38(doc)[0]
    pack=np.load(f/'adapters.npz')
    rr,idx=materials(doc,p['panel'])
    write(s.out/'inputs.json',dict(rows=rr,idx=idx))
    x,last=inp(rr)
    for j in range(28):
        s.fwd(x,j,32)
        s.log('replay B'+str(j),2+int(1.5*j))
    X=t.from_numpy(np.load(L/'update1/adapters.npz')['X']).cuda();U=t.from_numpy(pack['U']).cuda()
    with s.layers(28)as ls:
        l=ls[0];m=l.self_attn
        y=x[idx].unsqueeze(1).repeat(1,6,1,1,1);err=0.
        for i in range(len(idx)):
            delta=U[i].transpose(-1,-2)@X[i]
            true=delta.norm(dim=(1,2),dtype=t.float64)
            err=max(err,float((true-t.tensor(p['norm'][i],device='cuda')).abs().max()))
            h=y[i].flatten(0,1)
            def hook(mod,args,out):
                z=args[0].view(6,38,s.W,-1)
                change=(z[1:].flatten(1,2)@delta.transpose(1,2)).reshape(190,s.W,-1)
                return t.cat([out[:38],out[38:]+change])
            handle=m.v_proj.register_forward_hook(hook)
            try:h.copy_(s.block(l,h))
            finally:handle.remove()
    assert err<.0002
    del X,U,x
    for j in range(29,40):
        s.fwd(y.flatten(0,2),j,40)
        s.log('post B'+str(j),48+int((j-28)*4.5))
    scores=s.score(y.flatten(0,2),last[idx][:,None].expand(-1,6,-1).flatten()).reshape(len(idx),6,38,-1).cpu().numpy()
    orig=np.load(L/'reload1/scores.npy')
    olderr=float(abs(scores[:,[0,5]][:,:,[*range(20),*range(28,38)]]-orig[:,[0,1]]).max())
    new=read(M/'design.json')['rows'];matrix=np.load(M/'matrix.npy').reshape(-1,2,11)
    lookup={o['text']:matrix[i,0]for i,o in enumerate(new)}
    add=np.array([[lookup[rr[j]['text']]for j in ix[20:28]]for ix in idx])
    newerr=float(abs(scores[:,0,20:28,:11]-add).max())
    assert max(olderr,newerr)<.002 and np.isfinite(scores).all(),(olderr,newerr)
    np.save(s.out/'scores.npy',scores)
    write(s.out/'audit.json',dict(adapter=sha(f/'adapters.npz'),replay=olderr,natural=newerr,normerr=err,arms=['natural']+p['arms']))
if __name__=='__main__':run39(run)
