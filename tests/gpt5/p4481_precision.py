"""Bound the first-block contribution of low precision using identical BF16 inputs and weights."""
import p4481_pulse as pulse,p4481_predict as jvp
import p4481_source as src0
from p4481_source import (tan,flow,gpu,pred,paths,t0,ctl,sent,th,tr,fresh,lock,fit,p,n,r,LAST,BASE,need,read,save,check_write,
    file_sha,HUES,src,execute,logger,parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,
    Tokenizer,mat,nat,make,dataset,HEAD,base,center,plan_for)
ROOT=BASE/'precision';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='afad244c86004892d43b22c3304fa2c3b26ae08ffbaad10d649636eb1a8e30cf'
RULE=('Diagnostic after observing hs1 norm mismatch. 680 questions same frozen directions, dose 1/8 and 1/2. '
 'First block final query only. Require exact original BF16 and archived BF16 measured change magnitude within relative 1e-5, re-create '
 'archived analytic tangent norm within 1e-5 relative. Compare FP32 continuous directional derivative and FP32 '
 'finite difference on identical rounded BF16 inputs and weights vs native BF16. Fixed rotary angles. Differences '
 'include numerical kernel and operation ordering, not isolated proof of a rounding mechanism in the entire model. '
 'Principal check: R of frozen analytic prediction vs continuous change exceeds R vs native by .20 and positive '
 'family lower bound, 4000 resamples seed4475. Compare cancellation, report numerical discrepancies normalized by '
 'actual native shift energy. No retuning, no endpoint selection. GPU12GiB free, RAM9GiB disk1GiB 1200s.')
def design():
    return plan_for(__file__,'precision','P4481 在第一块定位输入传播的有限精度差异',
       '相同输入下，连续切向量对高精度增量的预测可能明显优于原生增量。',
       '只重放第一块，固定 BF16 输入与位置，比较天然轨迹、连续微分和两种前向实现。',RULE,dataset(sent),
       dict(seed=4440,parent=REF),['p4481_source.py','p4481_predict.py','p4481_pulse.py'],True,[0,1],
       'One block. Actual answer vector changes vs analytic estimates. Per question Gram matrices.')
def prior():
    need(file_sha(pulse.D/'index.json')==REF,'parent');b.prior(pulse);b.prior(jvp)
def run(q,s):
    t,old,log=base.n.runner(D,1200,12);t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'];save(D/'questions.json',q)
    with t.no_grad():
        net=old.Stream(q['snapshot']);keys=jvp.device(t,rows)
        spot=keys[-1];delta=t.from_numpy(np.load(jvp.D/'locked.npz')['shift']).cuda()
        meta=[old.inputs(net,rows[i:i+8]) for i in range(0,len(rows),8)]
        reg=t.from_numpy(paths.role(rows)).cuda();bs=t.arange(8,device='cuda')
        clean=[];native=[];ad=[];gram=[]
        with net.block(0) as layer:
            layer.requires_grad_(False)
            for j,(x,m,rot,_) in enumerate(meta):
                sl=slice(8*j,8*j+8);dx=t.zeros_like(x,dtype=t.float32)
                dx[bs,spot[sl]]=delta[sl]
                acts,hooks=jvp.capture(layer)
                try:y=old.apply(layer,x,m,rot)
                finally:
                    for h in hooks:h.remove()
                clean.append(y[:,-1].clone())
                ad.append(jvp.pathway(t,net,0,layer,x,m,rot,acts,dx,None,reg[sl],spot[sl])[0][:,-1].clone())
                native.append(t.stack([old.apply(layer,(x.float()+d*dx).bfloat16(),m,rot)[:,-1].float()-y[:,-1].float() for d in jvp.DOSES],1))
                del acts
            need(np.array_equal(old.bits(t.cat(clean)),np.load(sent.D/'main_hs01.npy',mmap_mode='r')[:,-1]),'natural')
            actual=t.cat(native).norm(dim=-1).cpu().numpy()
            need(np.allclose(actual,np.load(pulse.D/'level.npy')[:,1,:2,2],rtol=1e-5,atol=1e-9),'BF16 shifts')
            prev=t.cat(ad).norm(dim=-1).cpu().numpy();stored=np.load(jvp.D/'locked.npz')['level'][:,1,1]
            need(np.linalg.norm(prev-stored)/np.linalg.norm(stored)<1e-5,'JVP')
            log('native',1,7);layer.float()
            for j,(x,m,rot,_) in enumerate(meta):
                sl=slice(8*j,8*j+8);dx=t.zeros_like(x,dtype=t.float32)
                dx[bs,spot[sl]]=delta[sl]
                def fun(z):
                    Q,K,V=net.qkv(layer,z,tuple(a.float() for a in rot))
                    a=((Q[:,:,-1:]@K.transpose(-1,-2))*layer.self_attn.scaling).masked_fill(~m[:,:,-1:],-t.inf).softmax(-1)
                    h=z[:,-1]+layer.self_attn.o_proj((a@V).flatten(1))
                    return h+layer.mlp(layer.post_attention_layernorm(h))
                ref,dy=t.autograd.functional.jvp(fun,x.float(),dx)
                pack=[]
                for i,d in enumerate(jvp.DOSES):
                    diff=fun((x.float()+d*dx).bfloat16().float())-ref
                    z=t.stack([native[j][:,i],diff,ad[j]*d,dy*d],1).double()
                    pack.append(z@z.transpose(1,2))
                gram.append(t.stack(pack,1))
                if j%17==16:log('FP32',2+j//17,7)
        np.save(D/'gram.npy',t.cat(gram).cpu().numpy());log('done',7,7)
def score(q,s,first):
    gram=np.load(D/'gram.npy')
    need(q==read(D/'questions.json') and np.isfinite(gram).all(),'gram')
    report={};stats=[];tab=[]
    fam=np.array([v['family'] for v in q['cases']]);_,id0=np.unique(fam,return_inverse=True)
    ids=np.random.default_rng(4475).integers(id0.max()+1,size=(4000,id0.max()+1))
    def calc(x):
        y=np.bincount(id0,weights=x)
        return np.r_[y.sum(),y[ids].sum(1)]
    def interval(x):return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
    for j,d in enumerate(jvp.DOSES):
        g=gram[:,j]
        n=lambda i:g[:,i,i]
        e=lambda i,k:n(i)+n(k)-2*g[:,i,k]
        R=lambda i,k:1-calc(e(i,k))/calc(n(i))
        A=R(0,2);B=R(1,2);improve=interval(B-A)
        result=dict(native=interval(A),continuous=interval(B),gain=improve,fp32_jvp=interval(R(1,3)),
           numerical=interval(calc(e(0,1))/calc(n(0))),analytic=interval(calc(e(2,3))/calc(n(0))),
           passed=bool(improve[0]>.2 and improve[1]>0))
        report[str(d)]=result
        stats.append(dict(dose=d,**{k:v[0] for k,v in result.items() if k!='passed'}))
        for i,v in enumerate(q['cases']):tab.append(dict(id=v['case_id'],name=v['noun'],dose=d,norm=np.sqrt(np.maximum(g[i].diagonal(),0)).tolist()))
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
