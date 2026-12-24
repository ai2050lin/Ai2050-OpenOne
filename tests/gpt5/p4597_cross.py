"""Frozen name contrasts and role-centered projection at hs20."""
from p4597_grad import *
arms=['s64','pc64','coord64','amp64','s256','pc256','rand256']
def panel97():
    rr,c=panel96('test')
    tok=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    for r in rr:
        s=r['text'].replace('Usual blossom shade','Typical bloom shade')
        ids=tok.encode(s).ids
        need(s!=r['text'] and ids[:-7]==r['ids'][:-7] and len(ids)==len(r['ids']),'prompt')
        r.update(text=s,ids=ids)
    need(len({tuple(r['ids'][-7:])for r in rr})==1,'suffix')
    return rr,c
def branches97(r,x,d):
    ten=lambda z:t.as_tensor(z,device='cuda')
    u=np.load(D/'grad1/local/basis.npz');w=np.load(D96/'test1/local/basis.npz')
    A,P0,C,R=[ten(v) for v in (u['active'],w['pc'][:,:256],u['coord'],u['random'])]
    c=r.cc;n=330
    need(len(c)==552 and all(v['kind']=='color'for v in c[:n]),'panel')
    size=4*(len(c)+len(arms)*n)
    out=t.empty((size,r.W,5120),device='cuda')
    a,h=[ten([v[k]for v in c])for k in 'ab']
    need((r.end[a]==r.end[h]).all(),'length')
    off=0;ends=[];energy=[];checks={}
    mask=r.name[a[:n],:,None]
    delta=(x[a[:n]]-x[h[:n]])*mask
    def proj(v,U):return (v@U)@U.T
    sensitive=proj(delta,A[:,:64])
    mu=ten(w['mu'])[r.role[a[:n]]]
    for arm,U in zip(['full']+arms,[None,A[:,:64],P0[:,:64],C,R[:,:64],A,P0,R]):
        m=len(c) if arm=='full'else n
        ends.append(r.end[a[:m]].repeat_interleave(4))
        if arm.endswith('64'):
            z=proj(delta,U)
            if arm=='amp64':
                z=F.normalize(z,dim=-1)*sensitive.norm(dim=-1,keepdim=True)
                checks['amp']=float(abs(z.norm(dim=-1)-sensitive.norm(dim=-1)).max())
            energy.append(t.stack([delta.square().sum((1,2)),z.square().sum((1,2))],1))
        for start in range(0,m,32):
            sl=slice(start,min(m,start+32))
            L=x[a[sl]];H=x[h[sl]];X=L;Y=H
            if arm.endswith('64'):X=L-z[sl];Y=H+z[sl]
            if arm.endswith('256'):
                X=mu[sl]+proj(L-mu[sl],U);Y=mu[sl]+proj(H-mu[sl],U)
            keep=r.name[a[sl],:,None]
            for j,(q,v) in enumerate([(L,X),(L,Y),(H,X),(H,Y)]):
                out[off+4*start+j:off+4*sl.stop:4]=t.where(keep,v,q)
        off+=4*m
    need(off==size and checks['amp']<.0005,'branches')
    np.save(d/'energy.npy',cpu(t.stack(energy)))
    return out,cat(ends),checks
@t.inference_mode()
def run97(p,d):
    valid97('grad1')
    r=Model96(p,d,'test');x=r.x
    r.rows,r.cc=panel97()
    r.net.load('model.embed_tokens')
    ids=t.tensor([v['ids'][-7:] for v in r.rows],device='cuda')
    x[r.I[:,None],r.at]=r.net.net.model.embed_tokens(ids).float()
    r.net.net.model.embed_tokens.to_empty(device='meta')
    save(d/'rows.json',dict(rows=r.rows,cases=r.cc))
    r.log('suffix',1,42);t.cuda.empty_cache()
    output={}
    for l in range(40):
        if l==20:
            states,ends,checks=branches97(r,x,d)
            prev=raw(D96/'test1/local',20)[pos(r.rows)[1]<11]
            checks['prefix']=float(abs(cpu(x[r.name])-prev).max())
            print('hs20',checks,flush=True);need(checks['prefix']<.0005,'prefix')
            np.save(d/'questions.npy',cpu(x[r.valid&~r.name]))
            t.cuda.empty_cache()
        with r.net.block(l)as L:
            L.float().requires_grad_(False);r.step(L,x)
            if l>=20:
                r.step(L,states)
                if l in (25,31,39):
                    scores=cpu(r.scores(states[t.arange(len(ends),device='cuda'),ends+6]))
                    orig=cpu(r.scores(r.lens(x,r.I)))
                    k=len(r.cc)*4;y=scores[:k].reshape(-1,4,11)
                    rows=np.array([[v['a'],v['b']]for v in r.cc])
                    checks[str(l+1)]=float(abs(y[:,[0,3]]-orig[rows]).max())
                    need(np.isfinite(scores).all() and checks[str(l+1)]<.0005,'replay')
                    output[f'y{l+1}']=y
                    output[f'cut{l+1}']=scores[k:].reshape(len(arms),330,4,11)
                    output[f'nat{l+1}']=orig
        r.log('B'+str(l),l+2,42)
    np.savez(d/'measure.npz',arms=arms,**output)
    save(d/'checks.json',checks);print(checks,flush=True);r.log('done',42,42)
if __name__=='__main__':submit(sys.argv[-1],run97)
