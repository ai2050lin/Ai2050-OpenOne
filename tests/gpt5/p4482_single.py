"""Out-of-family part drive with one local part only. Test the other part without its own traces."""
import p4482_shared as sh
from p4482_shared import (init,source,sent,b,src,BASE,file_sha,read,save,need,f64,threadpool_limits,
    double,grid,fam,center,flow,np,execute,base,check_write,HUES,lines,donors)
ROOT=BASE/'single';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='a69bb753f074002c5a1737e5318596d9255a30aa760392140d6de88f0d199a1c'
ARMS=['base','self','source','shared','shift','alias','common','early','late']
L=len(ARMS);idx=ARMS.index
RULE=('After shared replay. P4478 PN same 85 genus pairs. Only source part available for target species. '
 'For each direction independently predict terminal writes from opposite field prompt at each layer plus '
 'signed mean flower minus fruit from pairs in all other families (equal pairs, same name type). '
 'Force all 40 terminal writes, identical last-token input, natural per-token norms and MLP. No target '
 'prefix used by prediction, no local paired name or sibling needed to generate own shared arm. Exposed '
 'questions, no new truth. Require nominal zero weights in family and explicitly mask out all such donors '
 'by index. Self and no offset source bit parity first 15 fields, all endpoints. Compare 11 centered scores '
 'across A vs B on target, naive same contrast as source (also what adding a shared output bias gives), '
 'zero, and rolled mean. Primary strict BOTH directions R>.10, delta>=.05 vs all controls with positive '
 'family lower and interaction R>.10 vs zero, same paired thresholds. Bootstrap 4000 seed4475 conditional '
 'on other-family estimates. Report raw output, hue agreement and B34 U9998 separately. Cross-name, mixed '
 'name part, early and late diagnostics. CUDA 2700s, reserve 1GiB, ≤8MiB expected.')
def design():
    return init(__file__,'single','单部位单名称预报另一部位，消除同物双部位回看',
        '其他科共享的花果写入差加在本物单侧记录上，能预报另一部位的同属物种差。',
        '逐层冻结末位写入，只从来源部位和异科对照推断目标。双向独立计分，同物另一名称独立对照。',RULE,
        dict(parent=REF,arms=ARMS),['p4482_lock.py','p4482_factor.py','p4482_reset.py','p4482_shared.py'],
        True,range(41),'Source-only plus other-family terminal writes, U9998 and first-token outputs')
def prior():
    b.prior(sh);need(file_sha(BASE/'verification.json')==REF,'shared audit')
    source(sent,['questions.json','main_base.npz','main_address.npz']+[f'main_hs{k:02d}.npy' for k in range(41)])
def run(q,s):
    save(D/'questions.json',q)
    t,old,log=base.n.runner(D,2700,12);t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'];N=len(rows);weights,peer=donors(q)
    np.savez(D/'donors.npz',weights=weights,peer=peer)
    weights=t.tensor(weights,device='cuda',dtype=t.float32)
    def parity(x,l):
        target=np.load(sent.D/f'main_hs{l:02d}.npy',mmap_mode='r')[:,-1]
        need(all(np.array_equal(old.bits(x[:,r]),target) for r in [0,1]),'terminal '+str(l))
    def split(x):
        u=x.float().reshape(2,85,2,2,-1)
        d=(u[0,:,0]-u[0,:,1]-u[1,:,0]+u[1,:,1])*.25
        z=t.stack([d,-d],1)
        return t.stack([z,-z]).reshape_as(x)
    fs=fam(q)
    valid=[]
    for label in np.unique(fs):
        ids=lambda x:t.tensor(np.flatnonzero(x),device='cuda')
        valid.append((ids(fs==label),ids(fs!=label)))
    def writes(W,l):
        x=W.float().reshape(2,85,2,2,-1)
        delta=(x[0]-x[1]).mean(1)
        out=t.empty_like(delta)
        for take,train in valid:out[take]=delta[train].mean(0)
        original=x.flip(0)
        def apply(d,alias=False):
            v=original.flip(3) if alias else original
            add=t.stack([d,-d])[:,:,None]
            return (v+add).reshape_as(W).to(W.dtype)
        src0=W.roll(340,0);shared=apply(out)
        return t.stack([W,W,src0,shared,apply(out.roll(1,-1)),apply(out,True),
              apply(out.mean(1,keepdim=True)),shared if l<28 else src0,shared if l>=28 else src0],1)
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states=[];meta=[];history=[]
        for i in range(0,N,8):
            x,mask,rot,_=old.inputs(net,rows[i:i+8])
            states.append(x);meta.append((mask,rot))
        Y=t.cat([x[:,-1] for x in states])[:,None,:].expand(-1,L,-1).contiguous()
        parity(Y,0);need(t.equal(Y,Y[:1].expand_as(Y)),'terminal token')
        for l in range(40):
            check_write(D,2**30)
            with net.block(l) as layer:
                mlp=layer.mlp;record=[];units=[]
                def tap(mod,args,value):record.append(value[:,-1].clone())
                hook=layer.self_attn.o_proj.register_forward_hook(tap)
                try:states=[old.apply(layer,x,m,r) for x,(m,r) in zip(states,meta)]
                finally:hook.remove()
                W=t.cat(record);A=writes(W,l)

                pre=Y+A
                for j in range(0,N,8):
                    v=t.nn.functional.pad(pre[j:j+8],(0,0,0,64-L))
                    mid=layer.post_attention_layernorm(v)
                    if l==34:
                        z=mlp.act_fn(mlp.gate_proj(mid))*mlp.up_proj(mid)
                        units.append(z[:,:L,9998].clone());M=mlp.down_proj(z)
                    else:M=mlp(mid)
                    Y[j:j+8]=(v+M)[:,:L]
                if l==34:np.save(D/'z.npy',old.bits(t.cat(units)))
                parity(Y,l+1)
                need(t.equal(Y[:,2],Y[:,0].roll(340,0)),'source replay')
                history.append(t.stack([split(v).square().sum(-1) for v in [A,Y]]))
                log('B'+str(l),l+1,41)
        np.save(D/'power.npy',t.stack(history).cpu().numpy())
        np.save(D/'scores.npy',base.util.logits(t,net,Y));log('done',41,41)


@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    f=fam(q);raw=np.load(D/'scores.npy');z=np.load(D/'z.npy')
    prev=np.load(sh.D/'scores.npy')[:,0];zz=np.load(sh.D/'z.npy')[:,0]
    need(q==read(D/'questions.json') and np.isfinite(raw).all(),'input')
    for i,n in [(0,0),(1,0),(2,340)]:
        need(np.array_equal(raw[:,i,:15],np.roll(prev[:,:15],n,axis=0)) and np.array_equal(z[:,i],np.roll(zz,n)),'control')
    pick=b.color(raw.reshape(-1,16),q).reshape(680,L)
    report={};stats=[]
    for name,x in [('color',center(raw)),('z',f64(z)[:,:,None])]:
        a=x.reshape(2,85,2,2,L,-1);D0=a[:,:,0]-a[:,:,1]
        for j,target in enumerate(['flower','fruit']):
            contrast=D0[j].transpose(2,0,1,3).reshape(L,85,-1)
            source0=contrast[2]
            shift=contrast[idx('shift')]
            real=contrast[0];pred=contrast[idx('shared')]
            eval0=lambda v,y,z0:flow.prev.test_forecast(v,y,z0,f)
            A=eval0(real,pred,source0);B=eval0(real,pred,shift);C=eval0(real,pred,np.zeros_like(real))
            I=eval0(real-source0,pred-source0,np.zeros_like(real))
            passed=all(v['passed'] and v['gain'][0]>=.05 for v in [A,B,C,I])
            report[name+'_'+target]=dict(shared=A,shift=B,zero=C,interaction=I,passed=passed)
            unroll=a[j].transpose(3,0,1,2,4).reshape(L,85,-1)
            part=pick[j*340:j*340+340]
            for k,tg in enumerate(contrast):
                r0=eval0(real,tg,source0);m=eval0(real-source0,tg-source0,np.zeros_like(real))
                rawfit=eval0(unroll[0],unroll[k],unroll[2])
                stats.append(dict(key=name,target=target,arm=ARMS[k],R=r0['R'][0],gain=r0['gain'][0],
                    interaction=m['R'][0],absolute=rawfit['R'][0],same=int((part[:,k]==part[:,0]).sum()),
                    same_hue=int(((part[:,k]==part[:,0])&(part[:,0]>=0)).sum()),hues=int((part[:,0]>=0).sum())))
    report['passes']=all(report['color_'+k]['passed'] for k in ['flower','fruit'])
    tab=[dict(id=v['case_id'],noun=v['noun'],field=v['field'],color=pick[k].tolist(),z=f64(z[k]).tolist())
            for k,v in enumerate(q['cases'])]
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
