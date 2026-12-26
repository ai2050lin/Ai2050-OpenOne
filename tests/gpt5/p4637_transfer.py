from p4637_dynamic import *
def materials(doc,pp):
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'));enc=lambda w:tok.encode(w).ids
    rows=doc['rows'];rr=[];by={};idx=[]
    templates=[('Plant guide\n','\nFlower color is generally'),('Field note\n','\nTypical blossom colour:'),('Botanical list\n','\nThe blooms are usually')]
    def reg(i,f):
        a=rows[i]['name'];u,v=templates[f];text=u+a+v
        if text not in by:
            assert enc(text)==enc(u)+enc(a)+enc(v)and len(enc(text))<=22
            by[text]=len(rr);rr.append(dict(ids=enc(text),text=text,i=i,f=f))
        return by[text]
    for a,b,e in pp:
        idx.append([reg(i,f)for f in range(3)for i in [a,a+1,b,b+1]])
    return rr,idx
@t.no_grad()
def run(doc):
    f=valid('dynamic1');p=read(f/'info.json')
    assert sha(f/'adapters.npz')==p['sha']and p['panel']==panel(doc)
    pack=np.load(f/'adapters.npz')
    rr,idx=materials(doc,p['panel'])
    write(s.out/'inputs.json',dict(rows=rr,idx=idx))
    x,last=inp(rr)
    for j in range(28):
        s.fwd(x,j,32)
        s.log('replay B'+str(j),2+int(1.5*j))
    X=t.from_numpy(pack['X']).cuda();U=t.from_numpy(pack['U'][:,:4]).cuda()
    with s.layers(28)as ls:
        l=ls[0];m=l.self_attn
        y=x[idx].unsqueeze(1).repeat(1,5,1,1,1);err=0.
        for i in range(len(idx)):
            delta=U[i].transpose(-1,-2)@X[i]
            true=delta.norm(dim=(1,2),dtype=t.float64)
            err=max(err,float((true-t.tensor(p['norm'][i][:4],device='cuda')).abs().max()))
            h=y[i].flatten(0,1)
            def hook(mod,args,out):
                z=args[0].view(5,12,s.W,-1)
                change=(z[1:].flatten(1,2)@delta.transpose(1,2)).reshape(48,s.W,-1)
                return t.cat([out[:12],out[12:]+change])
            handle=m.v_proj.register_forward_hook(hook)
            try:h.copy_(s.block(l,h))
            finally:handle.remove()
    assert err<.0002
    del X,U,x
    for j in range(29,40):
        s.fwd(y.flatten(0,2),j,40)
        s.log('post B'+str(j),48+int((j-28)*4.5))
    scores=s.score(y.flatten(0,2),last[idx][:,None].expand(-1,5,-1).flatten()).reshape(len(idx),5,12,-1).cpu().numpy()
    assert np.isfinite(scores).all()
    np.save(s.out/'scores.npy',scores)
    a=read(I/'guard.json');classes=scores[...,:11].argmax(-1).reshape(len(idx),5,3,4)
    y=classes[:,0];gold=np.array([doc['rows'][i]['gold']for i,j,k in p['panel']])
    ok=np.array([o['ok']for o in a['cases']]);stable=ok&(y==gold[:,None,None]).all((1,2))
    assert (stable[::2]==stable[1::2]).all()
    rec={}
    for j,key in enumerate(p['arms'][:4]):
        z=classes[:,j+1];teacher=z[:,:,0]==1;alias=z[:,:,1]==1;hold=(z[:,:,2:]==y[:,:,2:]).all((1,2))
        rec[key]={}
        for tag,m in [('base',ok),('stable',stable)]:
            rec[key][tag]=dict(n=int(m.sum()),sci=int(teacher[m].sum()),alt=int(alias[m].sum()),kept=int(hold[m].sum()),allSci=int((m&teacher.all(1)&hold).sum()),dual=int((m&alias.all(1)&teacher.all(1)&hold).sum()))
    write(s.out/'audit.json',dict(adapter=p['sha'],normerr=err,arms=['natural']+p['arms'][:4],stats=rec,qualified=np.where(stable)[0].tolist(),example=classes[2:4].tolist()))
if __name__=='__main__':launch(run)
