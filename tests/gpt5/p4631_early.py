from p4631_base import *
def getinput(rr):
    x,e=engine.inputs([r['ids']for r in rr]+[[0]*28])
    return x[:-1],e[:-1]
@t.no_grad()
def run(d):
    rr=d['rows'];x,last=getinput(rr);n=len(x)
    name,_=masks(last)
    assert (last[::2]==last[1::2]).all()
    feats=[];trace=[]
    for i in range(15):
        if i in (0,8,14):feats.append(feat(x,last).cpu().numpy())
        if i==14:break
        if i<8:s.fwd(x,i,36)
        else:
            if i==8:u=x.clone();old=x.clone()
            with s.layers(i)as ls:
                l=ls[0];branches=[]
                for j in range(0,n,40):
                    z=slice(j,j+40);m=name[z];a=x[z];b=u[z]
                    def writes(v,cut):
                        att=l.self_attn(l.input_layernorm(v),position_embeddings=s.rot,attention_mask=None)[0]
                        if cut:att=remove(att,m)
                        v.add_(att)
                        ff=l.mlp(l.post_attention_layernorm(v))
                        if cut:ff=remove(ff,m)
                        v.add_(ff)
                        return att,ff
                    A,F0=writes(a,False)
                    writes(b,True)
                    def norm(w):
                        q=(w[::2]-w[1::2])*m[::2,:,None]
                        return q.flatten(1).norm(dim=1)
                    branches.append(t.stack([norm(A),norm(F0),norm(A+F0),norm(a),norm(b)],1))
                trace.append(t.cat(branches).cpu().numpy())
        if i%3==0:check_write(B,8<<30)
        s.log('early B'+str(i),2+4*i if i<8 else 35+10*(i-8))
    err=float((((u[::2]-u[1::2])-(old[::2]-old[1::2]))*name[::2,:,None]).abs().max())
    src=mainrows(read(U/'design.json'))
    ix=[i for i,r in enumerate(src) if r['pair']<40 and r['frame']==0]
    assert [r['ids']for r in rr[-len(ix):]]==[src[i]['ids']for i in ix]
    replay=[float(abs(feats[k][-len(ix):]-np.load(U/'atlas1'/f'f{i}.npy',mmap_mode='r')[ix]).max())for k,i in enumerate([0,8,14])]
    print('error',err,replay)
    assert max([err]+replay)<.002 and t.isfinite(u).all()
    u=t.where(name[:,:,None],u,x)
    np.save(s.out/'features.npy',np.stack(feats))
    np.save(s.out/'trace.npy',np.stack(trace))
    for a,h in enumerate([x,u]):np.save(s.out/f'n{a}.npy',h.cpu().numpy())
    write(s.out/'audit.json',dict(n=n,err=err,replay=replay,old=ix))
if __name__=='__main__':start31(run)
