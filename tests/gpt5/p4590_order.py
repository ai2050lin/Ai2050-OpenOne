from p4590_trajectory import *
ARMS=[a+b for a in 'RTW' for b in ['00','10','01','11']]+['post']
def specification(panel):
    rr=panel['rows']
    keys={(z['id'],z['form'],z['frame']):i for i,z in enumerate(rr)}
    items=[]
    for a,b0,c in panel['triples']:
        for j,k in itertools.product(range(2),repeat=2):
            role=dict(R=(a,j),T=(a,1-j),W=(c,1-j))
            for arm in ARMS:
                idx=keys[(*role[arm[0] if arm!='post' else 'R'],k)]
                items.append(dict(id=a,form=j,frame=k,arm=arm,recipient=keys[a,j,k],K=idx,V=idx,mode='equal',window='all'))
    return items
@t.inference_mode()
def run(p,d):
    r=Trial(p,d);panel=jsonread(D/'panel.json')
    cases=specification(panel);save(d/'cases.json',cases)
    get=lambda key:t.tensor([v[key]for v in cases],device='cuda')
    rec=get('recipient');kd=get('K');vd=get('V')
    free=t.tensor([v['mode']=='free' for v in cases],device='cuda')
    gate=t.tensor([[v['window']in ('all',seg)for v in cases]for seg in ['mid','late']],device='cuda')
    x=r.x;n=len(x);W=r.W;I=r.I
    def warp(data,ix,src,normalize=False):
        ident=ix==src
        frac=((r.pos-r.lo[ix,None]).float()/(r.end[ix]-r.lo[ix]-1).clamp_min(1)[:,None]).clamp(0,1)
        j=(r.lo[src,None]+frac*(r.end[src]-r.lo[src]-1)[:,None])
        u0=data[src[:,None],j.floor().long()]
        u1=data[src[:,None],j.ceil().long()]
        beta=(j-j.floor())[...,None,None]
        y=t.lerp(u0,u1,beta)
        if normalize:
            target=t.lerp(t.linalg.vector_norm(u0,dim=-1,keepdim=True),t.linalg.vector_norm(u1,dim=-1,keepdim=True),beta)
            y=F.normalize(y,dim=-1)*target
        return t.where((~ident[:,None]&r.name[ix])[...,None,None],y,data[ix]).transpose(1,2)
    dose=[];errors=[]
    rev=t.tensor([[v['arm']!='post' and v['arm'][j]=='1' for v in cases] for j in (1,2)],device='cuda')
    postrev=t.tensor([v['arm']=='post' for v in cases],device='cuda')
    for l in range(40):
        with r.net.block(l)as L:
            L.float().requires_grad_(False);O=L.self_attn.o_proj
            if l==8:state=x[rec]
            if l>=8:
                kk,vv=[cat(list(z)).transpose(1,2).contiguous()for z in zip(*[r.parts(L,h)[1:]for h in x.split(32)])]
                original=t.empty((n,7,1),device='cuda')
                active=gate[int(l>=20)];details=[]
            def project(a,v):
                return O((a@v.repeat_interleave(5,1)).transpose(1,2).reshape(len(a),7,-1))
            for clean,h in ([(True,x)] if l<8 else [(True,x),(False,state)]):
                for i in range(0,len(h),32):
                    sl=slice(i,i+32);ix=(I if clean else rec)[sl]
                    u=h[sl];ii=I[:len(ix)];at=r.at[ix];dest=(ii[:,None],at)
                    q0,k0,v=r.parts(L,u);q,k=r.rotate(q0,k0)
                    z=F.scaled_dot_product_attention(q,k,v.repeat_interleave(5,1),is_causal=True)
                    o=O(z.transpose(1,2).reshape_as(u))
                    if l>=8:
                        qq=q.transpose(1,2)[dest].transpose(1,2)
                        visible=r.pos[:,None,None,:]<=at[:,None,:,None]
                        def att(key):
                            return ((qq@key.transpose(2,3))*L.self_attn.scaling).masked_fill(~visible,-t.inf).softmax(-1)
                        mask=r.name[ix,None,None,:]
                        a=att(k);seg=a*mask;native=project(seg,v)
                        norm=lambda t0:t.linalg.vector_norm(t0,dim=-1,keepdim=True)
                        if clean:original[ix]=norm(native)
                        else:
                            pk=warp(kk,ix,kd[sl],True);pv=warp(vv,ix,vd[sl])
                            # Permute only the donor memory slots. Query and recipient sequence stay in place.
                            inv=t.where(r.name[ix],r.lo[ix,None]+r.end[ix,None]-1-r.pos,r.pos)
                            def flip(x,on):
                                return t.where(on[sl,None,None,None],x.gather(2,inv[:,None,:,None].expand_as(x)),x)
                            pk=flip(pk,rev[0]);pv=flip(pv,rev[1]|postrev)
                            _,donorK=r.rotate(q0,pk)
                            donorK=flip(donorK,postrev)
                            donorK=t.where(mask.transpose(-1,-2),donorK,k)
                            aa=att(donorK);seg2=aa*mask
                            mass=seg.sum(-1,keepdim=True);newmass=seg2.sum(-1,keepdim=True)
                            conditional=seg2*(mass/newmass.clamp_min(1e-20))
                            raw=project(seg2,pv);target=original[ix]
                            new=project(conditional,pv)
                            scale=target/norm(new).clamp_min(1e-15)
                            adjusted=new*scale
                            err=((norm(adjusted)-target).abs()/target.clamp_min(1e-10)).amax((1,2))
                            # Keep non-name contribution unchanged except in free (unclamped) conditions.
                            change=t.where(active[sl,None,None],adjusted,0)-native
                            donorall=project(aa,t.where(mask.transpose(-1,-2),pv,v))
                            change=t.where(free[sl,None,None],donorall-project(a,v),change)
                            o[dest]=o[dest]+change
                            avg=lambda z:z.mean(tuple(range(1,z.ndim)))
                            details.append(t.stack([avg(mass),avg(newmass),avg(norm(raw)),avg(target),avg(scale),err,avg(norm(change))],1))
                    post=u+o
                    h[sl]=post+L.mlp(L.post_attention_layernorm(post))
            if l>=8:dose.append(cpu(cat(details)))
        if l%2==1:r.log(f'B{l}',l+1,41)
    full=cpu(r.scores(r.lens(x,I)));y=cpu(r.scores(r.lens(state,rec)));dose=np.stack(dose)
    old=np.load(D/'path1/local/scores.npz')['full']
    dr=float(abs(full-old).max());sel=np.array([z['arm']=='post'for z in cases])
    replay=float(abs(y[sel]-full[cpu(rec)[sel]]).max());err=float(dose[:,:,5].max())
    old=np.load(D/'kv1/local/scores.npz')['y']
    ca=jsonread(D/'kv1/local/cases.json')
    for a in 'RTW':
        delta=float(abs(y[[v['arm']==a+'00'for v in cases]]-old[[v['arm']==a+a for v in ca]]).max())
        replay=max(replay,delta)
    print('drift, post and reference, dose',dr,replay,err)
    np.savez(d/'scores.npz',full=full,y=y,dose=dose)
    need(np.isfinite(y).all()and np.isfinite(dose).all()and dr<.0002 and replay<.0002 and err<.001,'quality')
    r.log('done',41,41)
if __name__=='__main__':
    parent=verify90('kv1')
    stage90(sys.argv[-1],run,dict(arms=ARMS,plan=sha(D/'order.md'),path=sha(parent/'index.json')))
