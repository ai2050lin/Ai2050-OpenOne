from p4631_early import *
from transformers.models.qwen3.modeling_qwen3 import rotate_half
def applyrot(u,cos,sin):return u*cos+rotate_half(u)*sin
def kv(m,h):
    shape=(*h.shape[:2],-1,m.head_dim)
    return m.k_norm(m.k_proj(h).view(shape)),m.v_proj(h).view(shape)
def expand(h):return h.transpose(1,2)
def step(l,x,ends,tail,cut,ctl):
    # x is a full source trajectory including an independent replay of the suffix.
    # tail consists of four counterfactual copies of the final eight positions.
    m=l.self_attn
    c0,s0=[q[0]for q in s.rot]
    k,v=kv(m,l.input_layernorm(x))
    k=applyrot(k,c0[:,None],s0[:,None])
    name,_=masks(ends)
    def mixed(u):
        return t.where(name[:,:,None,None],meanpair(u),u)
    kk=t.stack([k,mixed(k),k,mixed(k)]).flatten(0,1)
    vv=t.stack([v,v,mixed(v),mixed(v)]).flatten(0,1)
    if cut:
        kk=t.cat([kk,ctl[0]]);vv=t.cat([vv,ctl[1]])
    else:
        ctl.extend([kk[-len(x):].clone(),vv[-len(x):].clone()])
    copies=len(tail)
    h=tail.flatten(0,1)
    rows=t.arange(len(h),device=h.device)
    pos=ends.repeat(copies)[:,None]+t.arange(-7,1,device=h.device)
    z=l.input_layernorm(h)
    q=m.q_norm(m.q_proj(z).view(len(h),8,-1,m.head_dim))
    ks,vs=kv(m,z)
    c=c0[pos][:,:,None];sn=s0[pos][:,:,None]
    q=applyrot(q,c,sn);ks=applyrot(ks,c,sn)
    kk[rows[:,None],pos]=ks
    vv[rows[:,None],pos]=vs
    def heads(a):return expand(a).repeat_interleave(m.num_key_value_groups,1)
    p=(expand(q)@heads(kk).transpose(-1,-2))*m.scaling
    p.masked_fill_(t.arange(s.W,device=h.device)>pos[:,None,:,None],-t.inf)
    p=p.softmax(-1)
    prob=(p[:,:,7,:]*name.repeat(copies,1)[:,None,:]).sum(-1)
    y=h+m.o_proj((p@heads(vv)).transpose(1,2).reshape_as(h))
    y=y+l.mlp(l.post_attention_layernorm(y))
    tail.copy_(y.view_as(tail))
    x.copy_(s.block(l,x))
    return prob.reshape(copies,len(x),-1)[:4]
def indices(d,fit):
    return [i for i,r in enumerate(d['rows'])if (d['pairs'][r['pair']]['panel']=='fit')==fit]
def earlydata(d,ix):
    path=valid('early1')
    _,last=getinput([d['rows'][i]for i in ix]);del _
    x=t.stack([t.from_numpy(np.load(path/f'n{j}.npy',mmap_mode='r')[ix])for j in (0,1)]).cuda()
    return x,last
@t.no_grad()
def run(d):
    train=sys.argv[3]=='fit'
    if not train:
        for k,h in read(B/'lock.json').items():assert sha(B/k)==h
    ix=indices(d,train)
    x,last=earlydata(d,ix);n=len(last)
    row=t.arange(n,device=x.device);pos=last[:,None]+t.arange(-7,1,device=x.device)
    v=x[:,row[:,None],pos]
    assert t.equal(v[0],v[1])
    tail=v[:,None].repeat(1,4,1,1,1)
    ctl=v[1].clone()
    trace=[];errors=[]
    for j in range(14,40):
        if j%4==2:check_write(B,5<<30)
        with s.layers(j)as ls:
            parts=[[],[]]
            for lo in range(0,n,32):
                sl=slice(lo,lo+32); cache=[]
                parts[0].append(step(ls[0],x[0,sl],last[sl],tail[0,:,sl],0,cache))
                tmp=t.cat([tail[1,:,sl],ctl[None,sl]])
                parts[1].append(step(ls[0],x[1,sl],last[sl],tmp,1,cache))
                tail[1,:,sl]=tmp[:4];ctl[sl]=tmp[4]
            mass=[t.cat(p,1) for p in parts]
            trace.append(t.stack(mass,1).flatten(0,1).cpu().numpy())
            er=(tail[:,0]-x[:,row[:,None],pos]).abs().amax().item()
            errors.append(er)
            if j==14:print('first replay',er);assert er<.002
        s.log('KV B'+str(j),3+(j-14)*3)
    pred=t.stack([s.score(v,t.full_like(last,7))for v in tail.transpose(0,1).flatten(0,1)]).cpu().numpy()
    ref=t.stack([s.score(w,last)for w in x]).cpu().numpy()
    audit=dict(native=float(abs(pred[:2]-ref).max()),fixed=float(abs(pred[6]-s.score(ctl,t.full_like(last,7)).cpu().numpy()).max()))
    gap=float(abs(pred[6]-pred[7]).max())
    if train:
        old=mainrows(read(U/'design.json'))
        oi=read(B/'early1/audit.json')['old']
        audit['archived']=float(abs(pred[0,:,:13]-np.load(U/'atlas1/scores.npy')[oi]).max())
        audit['both']=float(abs(pred[6,:336,:13]-np.load(U/'fit1/y.npy')[4]).max())
    print(audit,'gap',gap, 'raw hs max',max(errors))
    write(s.out/'checks.json',dict(audit=audit,gap=gap,revision=sha(B/'amend.md')))
    assert max(audit.values())<.002 and np.isfinite(pred).all() and np.isfinite(trace).all()
    np.save(s.out/'y.npy',pred)
    np.save(s.out/'mass.npy',np.stack(trace))
    write(s.out/'audit.json',dict(ix=ix,check=audit,raw_replay=errors,note=sha(B/'design-note.md')))
if __name__=='__main__':start31(run)
