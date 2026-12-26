from p4638_dynamic import *
def materials(doc,pp):
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'));enc=lambda w:tok.encode(w).ids
    rows=doc['rows'];rr=[];by={};idx=[]
    templates=[('Species record\n','\nTypical bloom colour is'),('Species record\n','\nBloom colour is typically'),('Plant record\n','\nFlower color usually is'),('Species record\n','\nTypical flower colour:'),('Botanic note\n','\nThe blossom color is'),('Plant form\n','\nLeaf color:'),('Plant form\n','\nLeaf arrangement:')]
    def reg(i,f):
        a=rows[i]['name'];u,v=templates[f];text=u+a+v
        if text not in by:
            assert enc(text)==enc(u)+enc(a)+enc(v)and len(enc(text))<=22
            by[text]=len(rr);rr.append(dict(ids=enc(text),text=text,i=i,f=f))
        return by[text]
    for a,b,e in pp:
        idx.append([reg(i,f)for f in range(7)for i in [a,a+1,b,b+1]]+[reg(e,0),reg(e,1)])
    return rr,idx
@t.no_grad()
def run(doc):
    f=valid('update1');p=read(f/'info.json')
    assert sha(f/'adapters.npz')==p['sha']and p['panel']==rows38(doc)[0]
    pack=np.load(f/'adapters.npz')
    old=I/'dynamic1';prior=read(old/'info.json')
    assert prior['arms'][2]=='adaptive' and prior['sha']==sha(old/'adapters.npz')
    oldpack=np.load(old/'adapters.npz')
    ox=dev(oldpack['X']);ou=dev(oldpack['U'][:,2])
    rr,idx=materials(doc,p['panel'])
    write(s.out/'inputs.json',dict(rows=rr,idx=idx))
    x,last=inp(rr)
    for j in range(28):
        s.fwd(x,j,32)
        s.log('replay B'+str(j),2+int(1.5*j))
    X=t.from_numpy(pack['X']).cuda();U=t.from_numpy(pack['U']).cuda()
    with s.layers(28)as ls:
        l=ls[0];m=l.self_attn
        y=x[idx].unsqueeze(1).repeat(1,6,1,1,1);err=0.
        for i in range(len(idx)):
            delta=t.cat([U[i].transpose(-1,-2)@X[i],(ou[i].T@ox[i])[None]])
            true=delta.norm(dim=(1,2),dtype=t.float64)
            err=max(err,float((true-t.tensor(p['norm'][i]+[prior['norm'][i][2]],device='cuda')).abs().max()))
            h=y[i].flatten(0,1)
            def hook(mod,args,out):
                z=args[0].view(6,30,s.W,-1)
                change=(z[1:].flatten(1,2)@delta.transpose(1,2)).reshape(150,s.W,-1)
                return t.cat([out[:30],out[30:]+change])
            handle=m.v_proj.register_forward_hook(hook)
            try:h.copy_(s.block(l,h))
            finally:handle.remove()
    assert err<.0002
    del X,U,x
    for j in range(29,40):
        s.fwd(y.flatten(0,2),j,40)
        s.log('post B'+str(j),48+int((j-28)*4.5))
    scores=s.score(y.flatten(0,2),last[idx][:,None].expand(-1,6,-1).flatten()).reshape(len(idx),6,30,-1).cpu().numpy()
    base=np.load(f/'path.npz')['start'].reshape(42,4,2,11).transpose(0,2,1,3).reshape(42,8,11)
    replay=float(abs(scores[:,0,:8,:11]-base).max())
    single=float(abs(scores[:,5,:4,:11]-np.load(I/'reload1/scores.npy')[:,3,:4,:11]).max())
    assert max(replay,single)<.002 and np.isfinite(scores).all(),(replay,single)
    np.save(s.out/'scores.npy',scores)
    write(s.out/'audit.json',dict(adapter=p['sha'],replay=replay,single=single,normerr=err,arms=['natural']+p['arms']+['single']))
if __name__=='__main__':launch(run)
