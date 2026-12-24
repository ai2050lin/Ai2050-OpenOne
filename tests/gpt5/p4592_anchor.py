from p4592_base import *
import torch as t
import torch.nn.functional as F
TAPS=[8,12,19]
class Trial:
    def __init__(self,p,d):
        _,old,self.log=b.entry(d)
        panel=jsonread(D/'anchorPanel.json');self.rows=rr=panel['rows']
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
TAPS=[8,20,26,32]
def panel92():
    guard();tk=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    src=jsonread(D/'panel.json')
    rows=[]
    for g in range(26,74):
        for j in [2,3,0,1,4,5]:
            v=src['rows'][6*g+j].copy()
            word=src['groups'][g]['names'][j//2][j%2]
            text='Plant listing.\nSpecies\n'+word+'\nTypical flower hue: "'
            ids=tk.encode(text).ids
            need(len(ids)==len(v['ids'])and ids[5:-7]==v['ids'][5:-7],'anchor span')
            v.update(text=text,ids=ids);rows.append(v)
    save(D/'anchorPanel.json',dict(rows=rows))
def design(testing):
    cases=[]
    for g in range(48):
        for j in range(2):
            ids=donors(g,j).tolist()
            for a,c in itertools.product(range(6),repeat=2):
                if ((a>=2 and c>=2)==testing)or (a==c==0):
                    cases.append([g,j,0,a,c,ids[0],ids[a],ids[c]])
    return np.array(cases)
@t.inference_mode()
def run(p,d):
    testmode=p['design']['testing'];r=Trial(p,d);cases=design(testmode)
    np.save(d/'cases.npy',cases)
    g,j,free,a,b0,rec,kd,vd=t.tensor(cases,device='cuda').T
    free=free.bool();x=r.x;I=r.I;n=len(I);W=r.W
    B=48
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
    def pool(x):
        v=x*r.name[...,None];return cpu(t.stack([v.sum(1)/r.name.sum(1,keepdim=True),x[I,r.end-1],x[I,r.lo]],1))
    metrics=[];natural={};reps={}
    for l in range(40):
        with r.net.block(l)as L:
            L.float().requires_grad_(False);O=L.self_attn.o_proj
            if l==8:state=x[rec[:,None],r.at[rec]].clone()
            if l>=8:
                rawK,rawV=[cat(list(z)).transpose(1,2).contiguous()for z in zip(*[r.parts(L,h)[1:]for h in x.split(32)])]
                original=t.empty((n,7,1),device='cuda')
                def project(a,v):return O((a@v.repeat_interleave(5,1)).transpose(1,2).reshape(len(a),7,-1))
                # Keep clean pre-block states while computing question-only replacements.
                x0=x.clone();logs=[];probe=[]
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
                    original[ix]=norm(project(a*r.name[ix,None,None,:],v))
            if l in TAPS:natural[str(l)]=cpu(original)
            if l>=8:
                for start in range(0,len(cases),B):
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
                    non=t.where(free[sub,None,None,None],aa,A)*(~mask)
                    write=t.where(free[sub,None,None],project(seg2,pv),adjusted)
                    result=project(non,v)+write
                    post=state[sub]+result;mlp=L.mlp(L.post_attention_layernorm(post))
                    state[sub]=post+mlp
                    if l in TAPS:
                        probe.append(t.stack([frame(z[:,-1])for z in (project(seg2,pv),new,adjusted,result,mlp,state[sub])],1))
                    logs.append(t.stack([mass.mean((1,2,3)),newmass.mean((1,2,3)),scale.mean((1,2)),err],1))
                metrics.append(cpu(cat(logs)))
                if l in TAPS:
                    np.save(d/f'local{l}.npy',cpu(cat(probe)))
        if l%2==1:r.log('B'+str(l),l+1,41)
    y=cpu(r.scores(state[:,-1]));full=cpu(r.scores(r.lens(x,I)))
    dose=np.stack(metrics);sel=(cases[:,3:5]==0).all(1)
    replay=float(abs(full[cases[sel,5]]-y[sel]).max());err=float(dose[:,:,3].max())
    np.savez(d/'scores.npz',y=y,full=full,dose=dose,**natural)
    if reps:np.savez(d/'features.npz',**reps)
    drift=float(abs(full-np.load(D/'anchor1/local/scores.npz')['full']).max())if testmode else 0.
    print('shape, RR, old, dose',y.shape,replay,drift,err,flush=True)
    need(np.isfinite(y).all()and np.isfinite(dose).all()and max(replay,drift)<.0002 and err<.001,'quality')
    r.log('done',41,41)
if __name__=='__main__':
    name=sys.argv[-1];testing=name.startswith('rest')
    if not testing:panel92()
    info=dict(testing=testing,designPlan=sha(D/'anchor.md'),anchors=sha(D/'anchorPanel.json'),cases=len(design(testing)))
    if testing:
        verify92('anchor1');check(D/'anchorPred.npz',jsonread(D/'anchorSeal.json')['pred'])
        info['seal']=sha(D/'anchorSeal.json')
    stage(name,run,**info)
