from p4593_base import *
import torch as t
import torch.nn.functional as F
class Trial:
    def __init__(self,p,d):
        _,old,self.log=b.entry(d)
        panel=jsonread(D/'panel.json');self.rows=rr=panel['rows']
        n=len(rr);W=max(len(r['ids'])for r in rr);self.W=W
        ten=lambda x:t.tensor(x,device='cuda')
        ids=ten([r['ids']+[0]*(W-len(r['ids'])) for r in rr])
        self.lo=ten([r['start']for r in rr]);self.end=ten([r['end']for r in rr])
        self.pos=t.arange(W,device='cuda')[None]
        self.name=(self.pos>=self.lo[:,None])&(self.pos<self.end[:,None])
        self.at=self.end[:,None]+t.arange(7,device='cuda')
        self.I=t.arange(n,device='cuda')
        self.net=net=old.Stream(p['snapshot']);net.net.requires_grad_(False)
        t.set_float32_matmul_precision('highest')
        net.net.model.norm.float();self.hues=p['choices']
        self.colors=net.net.lm_head.weight[ten(sum(self.hues,[]))].float().contiguous()
        net.net.lm_head.to_empty(device='meta')
        self.x=net.net.model.embed_tokens(ids).float().contiguous()
        net.net.model.embed_tokens.to_empty(device='meta')
        self.angle=net.rope(self.x[:1],self.pos)
    def logits(self,h):
        return F.linear(self.net.net.model.norm(h),self.colors)
    def scores(self,h):
        z=self.logits(h)
        return t.stack([x.logsumexp(-1) for x in z.split(list(map(len,self.hues)),dim=-1)],-1)
    def parts(self,L,h):
        a=L.self_attn;u=L.input_layernorm(h);W=self.W
        q=a.q_norm(a.q_proj(u).view(len(h),W,40,128))
        k=a.k_norm(a.k_proj(u).view(len(h),W,8,128))
        v=a.v_proj(u).view(len(h),W,8,128)
        return q.transpose(1,2),k.transpose(1,2),v.transpose(1,2)
    def rotate(self,q,k):
        q,k=self.net.rotate(q,k,*self.angle)
        return q,k.repeat_interleave(5,1)
    def lens(self,h,idx):return h[t.arange(len(idx),device='cuda'),self.end[idx]+6]
def cat(v):return t.cat(v,0)
def cpu(x):return x.cpu().numpy()
@t.inference_mode()
def run(p,d):
    testmode=p['stage'].startswith('test');r=Trial(p,d)
    cases=np.array(jsonread(D/'panel.json')['cases'])[slice(48,None)if testmode else slice(48)]
    np.save(d/'cases.npy',cases)
    sel=t.tensor(cases,device='cuda')
    rec=sel[:,0].repeat_interleave(36)
    kd=sel.repeat_interleave(6,dim=1).flatten()
    vd=sel.repeat(1,6).flatten()
    x=r.x;I=r.I;n=len(I);W=r.W
    if not testmode:
        ids=sorted({a for row in r.rows for a in row['ids']})
        np.savez(d/'lex.npz',ids=ids,E=cpu(t.stack([x[j,k] for j,k in [next((j,v['ids'].index(a))for j,v in enumerate(r.rows)if a in v['ids'])for a in ids]])))
        x=x[:144];I=I[:144];n=144
        r.name=r.name[:144];r.lo=r.lo[:144];r.end=r.end[:144];r.at=r.at[:144]
    B=72;stop=40 if testmode else 9
    # Last question position reads only. No label-conditioned operations.
    # Exact question positions. The prefix before the question cannot depend on a question-side intervention.
    def warp(data,ix,src,normalize=False):
        frac=((r.pos-r.lo[ix,None]).float()/(r.end[ix]-r.lo[ix]-1).clamp_min(1)[:,None]).clamp(0,1)
        off=r.lo[src,None]+frac*(r.end[src]-r.lo[src]-1)[:,None]
        z0=data[src[:,None],off.floor().long()]
        z1=data[src[:,None],off.ceil().long()]
        beta=(off-off.floor())[...,None,None]
        y=t.lerp(z0,z1,beta)
        if normalize:
            mag=t.lerp(norm(z0),norm(z1),beta)
            y=F.normalize(y,dim=-1)*mag
        return t.where(((ix!=src)[:,None]&r.name[ix])[...,None,None],y,data[ix]).transpose(1,2)
    norm=lambda v:t.linalg.vector_norm(v,dim=-1,keepdim=True)
    U=t.stack([q.mean(0)for q in r.colors.split(list(map(len,r.hues)),0)])*r.net.net.model.norm.weight
    def frame(h):return F.linear(h,U)
    meters=[];factors=[]
    for l in range(stop):
        with r.net.block(l)as L:
            L.float().requires_grad_(False);O=L.self_attn.o_proj
            if l==8:state=x[rec[:,None],r.at[rec]].clone()
            if l>=8:
                rawK,rawV=[cat(list(z)).transpose(1,2).contiguous()for z in zip(*[r.parts(L,h)[1:]for h in x.split(32)])]
                original=t.empty((n,7,1),device='cuda')
                def project(a,v):return O((a@v.repeat_interleave(5,1)).transpose(1,2).reshape(len(a),a.shape[2],-1))
                # Keep clean pre-block states while computing question-only replacements.
                x0=x.clone();logs=[];probe=[];qbase=[];kbase=[];gate0=[];up0=[]
            for start in range(0,n,32):
                ix=I[start:start+32];u=x[ix];ii=I[:len(ix)];at=r.at[ix]
                q,k,v=r.parts(L,u);q,k=r.rotate(q,k)
                z=F.scaled_dot_product_attention(q,k,v.repeat_interleave(5,1),is_causal=True)
                att=O(z.transpose(1,2).reshape_as(u))
                post=u+att
                x[ix]=post+L.mlp(L.post_attention_layernorm(post))
                if l>=8:
                    qq=q.transpose(1,2)[ii[:,None],at].transpose(1,2)
                    a=((qq@k.transpose(2,3))*L.self_attn.scaling).masked_fill(r.pos[:,None,None,:]>at[:,None,:,None],-t.inf).softmax(-1)
                    qbase.append(qq[:,:,-1:]);kbase.append(k)
                    base=L.post_attention_layernorm(post[ii,r.end[ix]+6])
                    gate0.append(L.mlp.act_fn(L.mlp.gate_proj(base)))
                    up0.append(L.mlp.up_proj(base))
                    original[ix]=norm(project(a*r.name[ix,None,None,:],v))
            if l>=8:
                qref,kref,gref,uref=map(cat,[qbase,kbase,gate0,up0])
                if l==8:before=frame(state[:,-1])
                Oread=(U@O.weight).reshape(11,40,128)
                for start in range(0,len(rec),B):
                    sub=slice(start,start+B);ix=rec[sub];at=r.at[ix];ii=I[:len(ix)]
                    u=x0[ix];dest=(ii[:,None],at);u[dest]=state[sub]
                    q0,k0,v=r.parts(L,u);q,k=r.rotate(q0,k0)
                    qq=q.transpose(1,2)[dest].transpose(1,2)
                    mask=r.name[ix,None,None,:]
                    visible=r.pos[:,None,None,:]<=at[:,None,:,None]
                    def attn(key):
                        return ((qq@key.transpose(2,3))*L.self_attn.scaling).masked_fill(~visible,-t.inf).softmax(-1)
                    A=attn(k);seg=A*mask
                    pk=warp(rawK,ix,kd[sub],True);pv=warp(rawV,ix,vd[sub])
                    _,k2=r.rotate(q0,pk)
                    km=t.where(mask.transpose(-1,-2),k2,k)
                    aa=attn(km);seg2=aa*mask
                    mass=seg.sum(-1,keepdim=True);newmass=seg2.sum(-1,keepdim=True)
                    new=project(seg2*(mass/newmass.clamp_min(1e-20)),pv)
                    target=original[ix];scale=target/norm(new).clamp_min(1e-15)
                    adjusted=new*scale
                    err=((norm(adjusted)-target).abs()/target.clamp_min(1e-10)).amax((1,2))
                    non=A*(~mask)
                    write=adjusted
                    result=project(non,v)+write
                    post=state[sub]+result;mlp=L.mlp(L.post_attention_layernorm(post))
                    state[sub]=post+mlp
                    if l==8:
                        # One A per key, one B per value. Preserve every original piece.
                        raw=seg2[::6,:,-1,5:16];ac=raw*(mass/newmass.clamp_min(1e-20))[::6,:,-1]
                        vv=pv.reshape(-1,6,6,8,W,128)[:,0].flatten(0,1).repeat_interleave(5,1)[:,:,5:16,:]
                        bw=t.einsum('nhtd,chd->nhtc',vv,Oread)
                        factors.append(tuple(cpu(z) for z in (raw,ac,bw,scale[:,-1,0])))
                    # Exact last-position decomposition. Split changes in non-name traffic separately.
                    def fixed(q1,k1):
                        def weights(k2):
                            logits=(q1@k2.transpose(2,3))*L.self_attn.scaling
                            return logits.masked_fill(~visible[:,:,-1:],-t.inf).softmax(-1)
                        a0=weights(k1)*mask;az=weights(t.where(mask.transpose(-1,-2),km,k1))*mask
                        w=project(az*(a0.sum(-1,keepdim=True)/az.sum(-1,keepdim=True).clamp_min(1e-20)),pv)
                        return w*(target[:,-1:]/norm(w).clamp_min(1e-15))
                    fixed0=fixed(qref[ix],kref[ix]);fixedq=fixed(qq[:,:,-1:],kref[ix])
                    live=L.post_attention_layernorm(post[:,-1])
                    g=L.mlp.act_fn(L.mlp.gate_proj(live));u=L.mlp.up_proj(live)
                    gd=L.mlp.down_proj((g-gref[ix])*(u+uref[ix])*.5)
                    ud=L.mlp.down_proj((u-uref[ix])*(g+gref[ix])*.5)
                    rawlast=project(seg2[:,:,-1:],pv)
                    probe.append(t.stack([frame(z) for z in (rawlast[:,0],new[:,-1],adjusted[:,-1],result[:,-1],mlp[:,-1],state[sub,-1],fixed0[:,0],fixedq[:,0],gd,ud)],1))
                    logs.append(t.stack([mass.mean((1,2,3)),newmass.mean((1,2,3)),scale.mean((1,2)),err],1))
                meters.append(cpu(cat(logs)))
                np.save(d/f'local{l}.npy',cpu(cat(probe)))
        if l%2==1 or l==stop-1:r.log('B'+str(l),l+1,stop+1)
    for key,a in zip(['A','Ac','B','amp'],zip(*factors)):np.save(d/(key+'.npy'),np.concatenate(a))
    dose=np.stack(meters);err=float(dose[:,:,3].max())
    need(np.isfinite(dose).all() and err<.001,'dose')
    if testmode:
        y=cpu(r.scores(state[:,-1]));full=cpu(r.scores(r.lens(x,I)))
        replay=float(abs(full[cases[:,0]]-y[::36]).max())
        need(np.isfinite(y).all()and replay<.0002,'RR')
        np.savez(d/'scores.npz',y=y,full=full,dose=dose,before=cpu(before))
    else:
        old=verify92('dev1')
        code=np.load(old/'cases.npy');prev=np.load(old/'local8.npy')[code[:,0]>=26]
        replay=float(abs(np.load(d/'local8.npy')[:,:6]-prev).max())
        need(replay<.0002,'prior')
        np.savez(d/'scores.npz',dose=dose,before=cpu(before))
    print('replay,dose',replay,err,flush=True)
    r.log('done',stop+1,stop+1)
if __name__=='__main__':stage93(sys.argv[-1],run)
