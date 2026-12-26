from p4636_edit import *
def materials(doc,pp):
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'));enc=lambda w:tok.encode(w).ids
    rows=doc['rows'];rr=[];by={};idx=[]
    templates=[('Species card\n','\nFlower colour usually is'),('Plant list\n','\nThe blossoms are generally'),('Plant form\n','\nLeaf color:'),('Plant form\n','\nLeaf arrangement:')]
    def reg(i,f):
        a=rows[i]['name'];u,v=templates[f];text=u+a+v
        if text not in by:
            assert enc(text)==enc(u)+enc(a)+enc(v)and len(enc(text))<=22
            by[text]=len(rr);rr.append(dict(ids=enc(text),text=text,i=i,f=f))
        return by[text]
    for a,b,e in pp:
        idx.append([reg(i,f)for f in range(4)for i in [a,a+1,b,b+1]]+[reg(e,0),reg(e,1)])
    return rr,idx
@t.no_grad()
def run(doc):
    f=valid36('edit1');p=read(f/'info.json')
    assert sha(f/'adapters.npz')==p['adapter']and p['panel']==panel(doc)
    pack=np.load(f/'adapters.npz')
    rr,idx=materials(doc,p['panel'])
    write(s.out/'inputs.json',dict(rows=rr,idx=idx))
    x,last=inp(rr)
    for j in range(28):
        s.fwd(x,j,32)
        s.log('replay B'+str(j),2+int(1.5*j))
    X=t.from_numpy(pack['X']).cuda();U=t.from_numpy(pack['U']).cuda()
    ratio=t.tensor([o['plain']/o['norm'][0]for o in p['audit']],device='cuda')
    U[:,0]*=ratio[:,None,None];U[:,1]*=.5
    with s.layers(28)as ls:
        l=ls[0];m=l.self_attn
        y=x[idx].unsqueeze(1).repeat(1,3,1,1,1);err=0.
        for i in range(len(idx)):
            delta=U[i].transpose(-1,-2)@X[i]
            true=delta.norm(dim=(1,2),dtype=t.float64)
            err=max(err,float((true-t.tensor([p['audit'][i]['plain'],.5*p['audit'][i]['norm'][1]],device='cuda')).abs().max()))
            h=y[i].flatten(0,1)
            def hook(mod,args,out):
                z=args[0].view(3,18,s.W,-1)
                change=(z[1:].flatten(1,2)@delta.transpose(1,2)).reshape(36,s.W,-1)
                return t.cat([out[:18],out[18:]+change])
            handle=m.v_proj.register_forward_hook(hook)
            try:h.copy_(s.block(l,h))
            finally:handle.remove()
    assert err<.0002
    del X,U,x
    for j in range(29,40):
        s.fwd(y.flatten(0,2),j,40)
        s.log('post B'+str(j),48+int((j-28)*4.5))
    scores=s.score(y.flatten(0,2),last[idx][:,None].expand(-1,3,-1).flatten()).reshape(len(idx),3,18,-1).cpu().numpy()
    ret=source(doc)
    base=np.stack([[ret[i][2]for i in [a,a+1,b,b+1]]for a,b,e in p['panel']])
    replay=float(abs(scores[:,0,:4,:11]-base).max())
    assert replay<.002 and np.isfinite(scores).all()
    np.save(s.out/'scores.npy',scores)
    write(s.out/'audit.json',dict(adapter=p['adapter'],replay=replay,normerr=err,arms=['natural','plain_at_margin','half_protected']))
if __name__=='__main__':launch36(run)
