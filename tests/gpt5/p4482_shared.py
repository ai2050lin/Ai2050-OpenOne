"""All-layer terminal replay. Test out-of-family part substitution and alternate names."""
import p4482_reset as rst
from p4482_reset import (init,source,sent,b,src,BASE,file_sha,read,save,need,f64,threadpool_limits,
    double,grid,fam,center,flow,np,execute,base,check_write,HUES,lines)
ROOT=BASE/'shared';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='a5002024736c1fe22c7748021c13bace7c4af7979c0a7336c52d3f7c7d86754c'
ARMS=['base','self','add8','own','shared','shift','aliasE','foreignE','aliasP','foreignP',
      'reverse','noE','noP','earlyP','lateP','clear28','clear35','clearAll','aliasBoth','sharedAliasP','mixNames']
L=len(ARMS);idx=ARMS.index
RULE=('Follow-up of reset. Existing 680 Qwen3 P4478 PN cases, no new input or truth. Recompute native attention '
 'writes before terminal residual at all 40 blocks. Within each name and pair write W=m+signed E+signed P+I. '
 'Replace writes by m+E+Pout where Pout averages all OTHER families (equal pair weighting, same name type). '
 'Keep native terminal MLP, norm, readout. Primary reproduce I of 11 centered color log masses, R>0.10 '
 'and gain >.05 lower>0 vs rolled Pout, also noninferior R vs own additive within .10 lower>-.10. '
 'Projection secondary. E from alternate name also compared to same control, foreign E and matched shared, '
 'same noninferiority vs shared. Secondary global part main effects vs noP. Primary family bootstrap 4000 '
 'seed4475 conditional on fixed template and donor means. Clear terminal residual interaction after selected '
 'blocks as diagnostics. Retain all arm scores, B34/9998 z, and residual per-pair interaction energies. '
 'Require native+self at all 41 boundaries, add8 replay prior reset.add8 and z, noE, noP produce zero I, '
 'reverse Pout swaps fields exactly. Donors and entity means are derived from all four actual cases, '
 'hence diagnostic sufficiency only, no forecasting of unseen facts. CUDA 2700s, 1GiB reserve.')
def design():
    return init(__file__,'shared','跨科花果写入替换和物名替换的全层组合检验',
        '用其他科的共享部位差与本对物名差相加，逐位置非线性仍可部分重现原有颜色交互。',
        '每层重放末位注意力的主效应，检验异科平均部位、换名物种项、旋转、逆序、缺项和清除对照。',RULE,
        dict(parent=REF,arms=ARMS),['p4482_lock.py','p4482_factor.py','p4482_reset.py'],True,range(41),
        'Terminal residual, attention write, MLP 9998, 11 final color scores')
def prior():
    b.prior(rst);need(file_sha(rst.D/'index.json')==REF,'reset')
    source(sent,['questions.json','main_base.npz','main_address.npz']+[f'main_hs{k:02d}.npy' for k in range(41)])
def donors(q):
    f=fam(q);mask=f[:,None]!=f[None,:]
    peer=np.array([next((i+j)%85 for j in range(1,85) if mask[i,(i+j)%85]) for i in range(85)])
    return mask/mask.sum(1,keepdims=True),peer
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
    def clear(x):return (x.float()-split(x)).to(x.dtype)
    def writes(W,l):
        u=W.float().reshape(2,85,2,2,-1)
        a,c=u[0,:,0],u[0,:,1];d,h=u[1,:,0],u[1,:,1]
        m=(a+c+d+h)*.25;e=(a-c+d-h)*.25;p=(a+c-d-h)*.25
        out=(weights@p.reshape(85,-1)).reshape_as(p)
        def combine(E,P):
            f=m+E;g=m-E
            return t.stack([t.stack([f+P,g+P],1),t.stack([f-P,g-P],1)]).reshape_as(W).to(W.dtype)
        shared=combine(e,out);zero=t.zeros_like(e)
        data=[W,W,clear(W) if l>=8 else W,combine(e,p),shared,combine(e,out.roll(1,-1)),
            combine(e.flip(1),out),combine(e[peer.tolist()],out),combine(e,p.flip(1)),combine(e,p[peer.tolist()]),
            combine(e,-out),combine(zero,out),combine(e,zero),combine(e,out if l<28 else zero),
            combine(e,out if l>=28 else zero),shared,shared,shared,combine(e.flip(1),out.flip(1)),
            combine(e,out.flip(1)),combine(e,out.mean(1,keepdim=True))]
        need(len(data)==L,'size')
        return t.stack(data,1)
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
                if l==8:Y[:,2]=clear(Y[:,2])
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
                for key in ['clearAll']+(['clear28'] if l==27 else [])+(['clear35'] if l==34 else []):
                    Y[:,idx(key)]=clear(Y[:,idx(key)])
                parity(Y,l+1)
                history.append(t.stack([split(v).square().sum(-1) for v in [A,Y]]))
                log('B'+str(l),l+1,41)
        np.save(D/'power.npy',t.stack(history).cpu().numpy())
        np.save(D/'scores.npy',base.util.logits(t,net,Y));log('done',41,41)

@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    f=fam(q);raw=np.load(D/'scores.npy');z=np.load(D/'z.npy')
    prev=np.load(rst.D/'scores.npy');zz=np.load(rst.D/'z.npy')
    need(q==read(D/'questions.json') and np.isfinite(raw).all() and np.isfinite(np.load(D/'power.npy')).all(),'input')
    for i,j in [(0,0),(1,0),(2,rst.loc(8,'add'))]:
        need(np.array_equal(raw[:,i,:15],prev[:,j,:15]) and np.array_equal(z[:,i],zz[:,j]),'parity '+str(i))
    pick=b.color(raw.reshape(-1,16),q).reshape(680,L)
    report={};stats=[]
    for key,x in [('color',center(raw)),('z',f64(z)[:,:,None])]:
        need(np.array_equal(x[:,idx('reverse')],np.roll(x[:,idx('shared')],340,axis=0)),'reverse')
        u=grid(x);I=double(u)
        P=(u[:,0]-u[:,1]).mean(1)
        for target,v in [('part',P),('interaction',I)]:
            y=v.reshape(85,2,L,-1).transpose(2,0,1,3).reshape(L,85,-1)
            w=y[0];get=lambda k:y[idx(k)]
            if target=='interaction':need(all(np.max(abs(get(k)))<1e-8 for k in ['noE','noP']),'null')
            for k,tg in zip(ARMS,y):
                est=flow.alignment(tg,w,f)
                R=flow.prev.ratio((w*w-(w-tg)**2).sum(1),(w*w).sum(1),f)
                stats.append(dict(key=key,target=target,arm=k,projection=est[0],lo=est[1],hi=est[2],R=R[0],
                    changes=int((pick[:,idx(k)]!=pick[:,0]).sum())))
            def check(a,c):return flow.prev.test_forecast(w,get(a),get(c),f)
            a=check('shared','shift');d=check('aliasE','foreignE')
            g=check('shared','own')['gain'];h=check('aliasE','shared')['gain']
            report[key+'_'+target]=dict(shared=a,relative=g,shared_pass=a['passed'] and g[1]>-.10,
                alias=d,alias_relative=h,alias_shift=check('aliasE','shift'),
                alias_pass=d['passed'] and check('aliasE','shift')['passed'] and h[1]>-.10,
                part=check('shared','noP'),mix=check('mixNames','shift'))
    tab=[dict(id=v['case_id'],field=v['field'],noun=v['noun'],color=pick[k].tolist(),z=f64(z[k]).tolist())
            for k,v in enumerate(q['cases'])]
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
