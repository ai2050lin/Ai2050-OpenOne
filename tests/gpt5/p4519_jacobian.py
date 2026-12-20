"""Local derivatives at saved states. No model edits, activation swaps or effects on actual answers."""
from p4519_base import *
DJ19=J19/'local'
def partial19(q,m,p,h):
    t,old,log=gpu_entry(DJ19,1800)
    net=old.Stream(q['snapshot'])
    index=h.ravel();ids=np.array([p[j]['j']for j in index]);n=len(index)
    last=t.tensor([p[j]['pos'][-1]for j in index],device='cuda')
    W=t.as_tensor(load17(q)[0][1,:2],device='cuda',dtype=t.float32)
    cols=[*range(14*128,15*128),*range(10*128,11*128)]
    with net.block(29)as a:
        O=a.self_attn.o_proj.weight[:,cols].detach().float().contiguous()
    mat=np.load(R18/'local/panel.npz')['effective']
    need(abs((W@O).cpu().numpy()-mat.T).max()<1e-4,'direct weight')
    files15(D17,['b34.npz'])
    for root in [DG,OD,RD,D16]:files15(root,[f'hs{i}.npy' for i in range(30,35)])
    def state(l):
        return t.as_tensor(raw17(m,ids,l),device='cuda')
    def mid(l):
        with np.load(D17/('b%d.npz'%l)) as f:return t.as_tensor(B17(f['mid'][index]),device='cuda')
    def checkstep(fn,x,target,dy,tag):
        totals=t.zeros(4,dtype=t.float64,device='cuda');out=[]
        for start in range(0,n,64):
            sl=slice(start,start+64)
            a=x[sl].detach().requires_grad_(True);c=dy[sl]
            y=fn(a,sl)
            totals[0]+=((y.detach()-target[sl])**2).double().sum()
            totals[1]+=(target[sl]**2).double().sum()
            dx=t.stack([t.autograd.grad(y,a,c[:,j],retain_graph=(j==0))[0]for j in range(2)],1)
            if start%512==0:
                with t.no_grad():
                    d=t.randn_like(a)*a.square().mean(1,keepdim=True).sqrt()
                    step=.003
                    delta=(fn(a+step*d,sl)-fn(a-step*d,sl))/(2*step)
                    direct=(dx*d[:,None]).sum(-1);test=(c*delta[:,None]).sum(-1)
                    totals[2]+=(direct-test).double().square().sum();totals[3]+=test.double().square().sum()
            out.append(dx)
        v=totals.cpu().numpy();err=float(np.sqrt(v[0]/v[1]));fd=float(np.sqrt(v[2]/v[3]))
        info[tag]=dict(relative=err,finiteDifference=fd)
        need(np.isfinite(v).all()and err<.07 and fd<.03,'local '+tag+str(info[tag]))
        return t.cat(out)
    paths={};info={}
    def record(tag,grad):
        paths[tag]=(grad@O).cpu().numpy()
    for l in range(34,28,-1):
        check_write(DJ19,256*2**20)
        with net.block(l)as layer:
            layer.requires_grad_(False).float()
            y=mid(l)
            if l==34:
                def up(z,sl):
                    return t.nn.functional.linear(layer.post_attention_layernorm(z),layer.mlp.up_proj.weight[[9998,7339]])
                ref=t.as_tensor(np.load(TR17/'local/projection.npz')['measured'][index,1,:2],device='cuda')
                grad=checkstep(up,y,ref,t.eye(2,device='cuda')[None].expand(n,-1,-1),'norm34')
                invs=(y.square().mean(-1)+net.cfg.rms_norm_eps).rsqrt()
                record('fixed',W[None]*invs[:,None,None]);record('norm34',grad)
            else:
                def mlp(z,sl):return layer.mlp(layer.post_attention_layernorm(z))
                grad=grad+checkstep(mlp,y,state(l+1)-y,grad,'mlp%d'%l)
                record('mlp%d'%l,grad)
            if l>29:
                x=state(l)
                K,V=[t.as_tensor(B17(np.load(D19/f'{name}{l}.npy')),device='cuda')for name in ['k','v']]
                width=K.shape[2];steps=t.arange(width,device='cuda')[None,None,None]
                def attention(z,sl):
                    q1,k1,v1=net.qkv(layer,z[:,None],net.rope(z[:,None],last[sl,None]))
                    before=steps<last[sl,None,None,None]
                    kk=t.cat((K[sl].repeat_interleave(5,1),k1),2)
                    vv=t.cat((V[sl].repeat_interleave(5,1),v1),2)
                    mask=t.cat((before,t.ones_like(before[:,:,:,:1])),3)
                    a=layer.self_attn
                    prob=((q1@kk.transpose(-1,-2))*a.scaling).masked_fill(~mask,-t.inf).softmax(-1)
                    return a.o_proj((prob@vv).reshape(len(z),-1))
                grad=grad+checkstep(attention,x,y-x,grad,'att%d'%l)
                record('att%d'%l,grad)
                del K,V
        log('reverse B%d'%l,35-l,7)
    np.savez(DJ19/'partial.npz',**paths)
    save(DJ19/'conclusion.json',dict(layers=info,n=n,order=list(paths),test='VJP vs symmetric finite differences on five 64-row shards per sublayer, local increments only. Scale .003 times RMS, fixed preceding keys. Separate residual identity. Propagate actual natural BF16 anchors in FP32.'))
    log('done',7,7)
def main19():
    act=sys.argv[1];need(act in ['plan','local','verify'],'act')
    q=prior19();m,p,h,tr,te=addresses19()
    plan=plan19(q,__file__,dict(common=SPEC19,procedure='Local FP32 VJP of B34 up rows through RMS, attention 34 and B30..33 and MLP29, projected onto B29 H14,H10. Each sublayer re-anchored at its observed BF16 input. Clean local update vs saved residual increment relative error <7%, VJP vs central derivative pooled relative error <3% each. No network perturbation. Outputs ordered from direct to full derivative. 2464 primary prompts only.'),[G19],['p4508_local.py','p4440_order.py','p4469_cuda.py'])
    print(parent.now(),digest(plan),flush=True)
    if act=='plan':return
    if act=='local':
        with GpuLease():
            d,ix=begin16(J19,plan,True)
            try:
                os.environ.update(AI2050_TEST_WORK_DIR=str(d),USE_PYTORCH_KERNEL_CACHE='0')
                partial19(q,m,p,h);ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:end16(d,ix)
    need(read(J19/'offline_plan.json')==plan and read(DJ19/'runtime.json')['runtime']==b.runtime_identity(),'plan')
    with np.load(DJ19/'partial.npz')as f:
        need(f.files==book(J19)['order']and all(f[s].shape==(2464,2,256)and np.isfinite(f[s]).all()for s in f.files),'partial')
    print(parent.now(),check19(J19))
if __name__=='__main__':main19()
