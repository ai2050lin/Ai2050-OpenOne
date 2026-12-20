"""Distinguish residual persistence, later attention writes and regeneration from additive inputs."""
import p4482_factor as factor
from p4482_factor import (lk,init,source,sent,paths,b,src,BASE,file_sha,read,save,need,f64,threadpool_limits,
    double,grid,fam,center,flow,np,execute,base,check_write,HUES,lines)
ROOT=BASE/'reset';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='76959ff88bbd2690e05ecde48913fba082a55b7a374053c71769c34ed07d5bf2'
CUTS=[8,16,24,28,30,32,34,35,38]
MODES=['free','roll','fixed','add','sham','later']
ARMS=['base','self']+[str(l)+'_'+k for l in CUTS for k in MODES]
L=len(ARMS)
def loc(l,k):return ARMS.index(str(l)+'_'+k)
RULE=('Qwen3-14B 680 previously exposed P4478 PN sentences. Terminal only. I=difference of A vs B flower '
 'minus A vs B fruit with names separate. Remove signed I/4 at hs[l] preserving additive main effects. '
 'Compare free later attention with rotated equal-dose residual, or clamp all later attention writes to '
 'their original values (fixed), their additive part (add), or rotated interaction subtraction (sham). '
 'Later-only leaves boundary alone and uses additive attention. Natural earlier tokens never changed. '
 'Measure projected reduction of I in 11 centered first-color log masses and B34/U9998 z. '
 'Prespecified primary hs32: free loss over rotation >.10, lower>0. Same for fixed-minus-add retained '
 'projection and sham-minus-add; nominal dose ratios [.95,1.05]. Family bootstrap 4000 seed4475. '
 'Report descriptive sweep, strict R=1-SSE/SST to natural, no layer selection for confirmation. '
 'Base and self native parity all 41 positions at terminal, first 15 fields of scores and 9998 z. '
 'Cost 3600s 1GiB reserve. No new botanical truth or editing.')
def design():
    return init(__file__,'reset','答案位的交互被清除后，注意力写入与逐位置计算各能恢复多少',
        '末位已有交互和后续注意力写入各自影响物种与部位的颜色差异。',
        '双因素正交分解，仅去掉末位交互，分开自由传播、冻结注意力、去掉后续写入交互和剂量匹配错位。',
        RULE,dict(parent=REF,arms=ARMS),['p4482_lock.py','p4482_factor.py'],True,range(41),
        'Answer, residual interaction and attention o_proj, B34 unit product, final scores')
def prior():
    b.prior(factor);need(file_sha(factor.D/'index.json')==REF,'factor')
    source(sent,['main_address.npz','main_base.npz','questions.json']+[f'main_hs{k:02d}.npy' for k in range(41)])
def run(q,s):
    save(D/'questions.json',q)
    t,old,log=base.n.runner(D,3600,12)
    t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'];N=len(rows);need(N==680 and L==len(ARMS)<=64,'size')
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    def parity(x,l):
        target=np.load(sent.D/f'main_hs{l:02d}.npy',mmap_mode='r')[:,-1]
        need(all(np.array_equal(old.bits(x[:,r]),target) for r in [0,1]),'terminal '+str(l))
    def erase(v):
        x=v.float()
        u=x.reshape(2,85,2,2,-1)
        i=(u[0,:,0]-u[0,:,1]-u[1,:,0]+u[1,:,1])*.25
        z=t.stack([i,-i],1)
        adjust=t.stack([z,-z]).reshape_as(x)
        a=(x-adjust).to(v.dtype);r=(x-adjust.roll(1,-1)).to(v.dtype)
        powers=t.stack([w.square().sum() for w in [adjust,x-a.float(),x-r.float()]])
        return a,r,powers
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states=[];meta=[];dose=[];amps=[];levels=[]
        for i in range(0,N,8):
            x,mask,rot,_=old.inputs(net,rows[i:i+8])
            states.append(x);meta.append((mask,rot))
        ends=[x[:,-1][None].expand(L,-1,-1).contiguous() for x in states]
        parity(t.cat(ends,1).transpose(0,1),0)
        for l in range(40):
            check_write(D,2**30)
            with net.block(l) as layer:
                att=layer.self_attn;mlp=layer.mlp
                if l<min(CUTS):
                    states=[old.apply(layer,x,m,r) for x,(m,r) in zip(states,meta)]
                    ends=[x[:,-1][None].expand(L,-1,-1).contiguous() for x in states]
                else:
                    if l in CUTS:
                        A,R,d=erase(t.cat([v[0] for v in ends]));dose.append(d)
                        for j,Y in enumerate(ends):
                            for k in ['free','fixed','add','sham','roll']:
                                Y[loc(l,k)]=(R if k=='roll' else A)[j*8:j*8+8]
                    writes=[];units=[]
                    def tap(mod,args,value):writes.append(value[:,-1].clone())
                    hook=att.o_proj.register_forward_hook(tap)
                    try:new=[old.apply(layer,x,m,r) for x,(m,r) in zip(states,meta)]
                    finally:hook.remove()
                    need(len(writes)==85,'hook')
                    W=t.cat(writes);A1,R1,d=erase(W);amps.append(d)
                    arms=lambda modes:[loc(c,k) for c in CUTS if c<=l for k in modes]
                    keep=arms(['fixed']);add=arms(['add','later']);sham=arms(['sham'])
                    for j,(mask,rot) in enumerate(meta):
                        ix=slice(8*j,8*j+8);raw=states[j];Y=ends[j]
                        _,K,V=net.qkv(layer,raw,rot)
                        last=net.qkv(layer,pack(Y),tuple(v[:,-1:].expand(-1,64,-1) for v in rot))
                        q1,k1,v1=[x[:,:,:L].permute(2,0,1,3) for x in last]
                        pieces=[]
                        for beg in range(0,L,8):
                            end=min(L,beg+8);size=end-beg;cut=slice(beg,end)
                            def kv(z,y):
                                buf=z[None].expand(size,-1,-1,-1,-1).clone()
                                buf[:,:,:,-1]=y[cut]
                                return buf
                            a=kv(K,k1);v=kv(V,v1)
                            qx=q1[cut].flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
                            o=t.nn.functional.scaled_dot_product_attention(qx,a.flatten(0,1),v.flatten(0,1),
                                 attn_mask=mask.repeat(size,1,1,1),scale=att.scaling)
                            pieces.append(o[:,:,-1].reshape(size,8,5120).contiguous())
                            del a,v,qx,o
                        heads=t.cat(pieces)
                        write=att.o_proj(pack(heads))
                        need(t.equal(write[:,0],W[ix]),'attention replay '+str(l))
                        write[:,keep]=W[ix,None];write[:,add]=A1[ix,None];write[:,sham]=R1[ix,None]
                        pre=pack(Y)+write
                        mid=layer.post_attention_layernorm(pre)
                        if l==34:
                            z=mlp.act_fn(mlp.gate_proj(mid))*mlp.up_proj(mid)
                            units.append(z[:,:L,9998].clone());M=mlp.down_proj(z)
                        else:M=mlp(mid)
                        ends[j]=unpack(pre+M)
                    states=new
                    if l==34:np.save(D/'z.npy',old.bits(t.cat(units)))
                out=t.cat(ends,1).transpose(0,1).contiguous()
                parity(out,l+1)
                need(t.equal(out[:,0],t.cat([x[:,-1] for x in states])),'baseline')
                log('B'+str(l),l+1,41)
        np.savez(D/'energy.npz',res=t.stack(dose).cpu().numpy(),att=t.stack(amps).cpu().numpy())
        del states,ends
        np.save(D/'scores.npy',base.util.logits(t,net,out));log('done',41,41)

@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    f=fam(q);raw=np.load(D/'scores.npy');arr=np.load(D/'energy.npz')
    z=np.load(D/'z.npy');ref=np.load(sent.D/'main_address.npz')['z']
    need(q==read(D/'questions.json') and np.isfinite(raw).all(),'scores')
    need(all(np.array_equal(z[:,k],ref) for k in [0,1]) and
        all(np.array_equal(raw[:,k,:15],np.load(factor.D/'scores.npy')[:,0,:15]) for k in [0,1]),'baseline')
    pick=b.color(raw.reshape(-1,16),q).reshape(680,L)
    stats=[];rep={}
    for name,x in [('color',center(raw)),('unit',f64(z)[:,:,None])]:
        y=double(grid(x)).reshape(85,2,L,-1).transpose(2,0,1,3).reshape(L,85,-1)
        W=y[0];proj=lambda t:flow.alignment(t,W,f)
        for j,l in enumerate(CUTS):
            if l>34 and name=='unit':continue
            a={k:y[loc(l,k)] for k in MODES}
            gain=proj(a['roll']-a['free']);later=proj(a['fixed']-a['add']);sham=proj(a['sham']-a['add'])
            ratio=lambda v:float(np.sqrt(v[2]/max(1e-12,v[1])))
            rd=ratio(arr['res'][j]);ad=ratio(arr['att'][l-min(CUTS):].sum(0))
            ok=lambda v,r:.95<=r<=1.05 and v[0]>.1 and v[1]>0
            rep[name+str(l)]=dict(res=gain,att=later,sham=sham,dose=[rd,ad],res_pass=ok(gain,rd),
                att_pass=ok(later,ad) and ok(sham,ad))
            for k,tg in a.items():
                est=proj(tg);R=1-float(((tg-W)**2).sum()/(W**2).sum())
                stats.append(dict(target=name,level=l,mode=k,retained=est[0],lo=est[1],hi=est[2],R=R,
                    changes=int((pick[:,loc(l,k)]!=pick[:,0]).sum())))
    tab=[dict(id=v['case_id'],field=v['field'],noun=v['noun'],color=pick[k].tolist(),z=f64(z[k]).tolist())
            for k,v in enumerate(q['cases'])]
    return rep,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
