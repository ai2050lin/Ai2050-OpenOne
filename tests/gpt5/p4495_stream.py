"""Name-position Jacobian with clean exogenous MLP events only. No use of measured target changes to fit."""
from p4495_base import *
import p4495_trace as failed
from p4495_trace import broadcast,setup,clean,reference,tasks,rowscores
from contextlib import ExitStack
ROOT=BASE/'stream';D=ROOT/'local';PF=ROOT/'preflight.json'
VARS=['all','noW','noV','noGate','noUp','noMLP','noAtt','spin']
ARMS=['large5','large20','odd5','odd20']+VARS[1:]+['direct5','direct20','sum5','sum20']
idx=ARMS.index
BAD='0049af045ecb858e59c087c238eba5aeb9093a4a22aae43d85ad4689e67209a0'
def prior():
    prior95()
    need(file_sha(failed.D/'index.json')==BAD and read(failed.D/'index.json')['state']=='failed','trace')
    need(src.inventory(failed.D)==read(failed.D/'index.json')['files'],'failed files')
def design():
    return plan95(__file__,'stream','物名写入经原生层导数能否预报两头的内容及颜色',
       '在物名结束前逐层传播天然 MLP 写入的改变，比直接相加更能预报两头 V 及颜色的个体差。',
       '在原始自然 BF16 前缀上分支，FP32 传播注意力权重与值、门和上投影的一阶响应。真值仅供评分。',
       'Qwen3-14B, old paired families. Natural MLP dose only at name span. 50% subtraction of '
       'centred write or symmetric 2% residual scale. Prefix dedup exact, V parity required. '
       'FP32 local analytic derivative vs autograd JVP at first batch B6..29 relative <.001 each. '
       'Forward block RMS relative <.02. Nominal V256 and centered ten-color change via frozen '
       'P4494 J, each scored alone and species by part double difference. Primary large B5..12. '
       'Require R>.10 gain>=.05 lower>0 vs historical direct (renorm) and rolled clean input '
       'for both panels. Removal diagnostics only for large B5..12. Late B20..27 and small compare '
       'to direct and no prediction, report native and tail32 separately. No inference from failed '
       'resolution. 4000 family draws seed4475. 72 MiB CUDA 2700s. Memory retry only. Chunk value projections and release unused buffers.',
       dict(arms=ARMS,head=[list(v) for v in HEAD.items()],windows=[list(v) for v in upstream.WINDOWS],failed_index=BAD),['p4495_trace.py'],True)
def value0(t,net,layer,l,x,dx,q,row,valid):
    ln=layer.input_layernorm
    a=layer.self_attn;h=HEAD[l]//net.G
    sl=slice(128*h,128*h+128)
    base=t.tensor(packet(l,q)[2],device='cuda',dtype=t.float32)[row]
    val=a.v_proj(ln(x))[...,sl].float()
    need(t.equal(val[valid],base[valid]),'V reference')
    w=a.v_proj.weight[sl].float()
    out=[]
    for a0 in range(0,len(x),20):
        z=slice(a0,a0+20)
        _,dv=tr.norm(t,ln,x[z].float()[:,:,None],dx[z])
        out.append((dv@w.T)*valid[z,:,None,None])
    return merge(t,q,l,t.cat(out))
@threadpool_limits.wrap(limits=3)
def run(q,s):
    t,old,log=runner(D);rows=q['cases']
    with t.no_grad():
        net=old.Stream(q['snapshot'])
        states,meta,row,col,valid,bins,angles,mat,devpos,h=setup(t,old,net,q)
        def take(xs):return t.cat(xs)[row[:,None],col]
        dx=t.zeros((680,10,len(ARMS),5120),device='cuda')
        errs=[];changes=[];curve=[]
        for l in range(31):
            with net.block(l) as layer:
                layer.requires_grad_(False)
                if l<5:
                    clean(t,old,layer,states,meta,False)
                    if l==4:log('prefix',5,31)
                    continue
                x=take(states)
                if l in HEAD:t.cuda.empty_cache()
                if l in HEAD:changes.append(value0(t,net,layer,l,x,dx,q,row,valid))
                if l==30:break
                pref=[]
                for start in [0,340]:
                    r=int(row[start]);u=int(col[start,0]);r0=r%8
                    _,k,v=net.qkv(layer,states[r//8],meta[r//8][1])
                    pref.append(tuple(z[r0:r0+1,:,u-int(h[start]):u].float() for z in (k,v)))
                active=next((i for i,(a,b0) in enumerate(upstream.WINDOWS) if a<=l<b0),None)
                mids,pre=clean(t,old,layer,states,meta,active is not None)
                if active is not None:
                    mu=mat@t.cat(mids[:DEV//8])[devpos].float()
                    sub=take(mids).float()-mu[bins.clamp_max(99)]
                    small=.02*sub*(take(pre).float().norm(dim=-1,keepdim=True)/sub.norm(dim=-1,keepdim=True).clamp_min(1e-12))
                    del mu
                del mids,pre
                target=take(states).float()
                layer.float()
                check=[];err=None
                if l>5:
                    for i in (0,1):
                        end=(i+1)*340
                        for j in range(i*340,end,20):
                            sl=slice(j,j+20)
                            u,v,err0=broadcast(t,layer.self_attn,x[sl].float(),dx[sl,:,:idx('direct5')],net,layer,
                                   tuple(z[sl] for z in angles),pref[i],j==0)
                            if j==0:err=err0
                            check.append(u)
                            dx[sl,:,:idx('direct5')]=v
                    err1=float((t.cat(check)[valid]-target[valid]).norm()/target[valid].norm())
                    need(err<.001 and err1<.02,'derivative '+str([l,err,err1]))
                    errs.append([l,err,err1])
                if active is not None:
                    large=-.5*sub
                    for j in [active,idx('direct5')+active]:dx[:,:,j]+=large
                    for j in [2+active,idx('sum5')+active]:dx[:,:,j]+=small
                    if active==0:
                        dx[:,:,4:idx('spin')]+=large[:,:,None]
                        dx[:,:,idx('spin')]+=large.roll(1,-1)
                    del small,large,sub
                dx*=valid[:,:,None,None]
                curve.append(dx.norm(dim=3).square().sum(1).cpu().numpy())
                del target,x,pref
                if l in (6,10,16,23,28,29):t.cuda.empty_cache()
                log('name'+str(l),l+1,31)
        out=np.concatenate(changes,-1)
        need(np.isfinite(out).all(),'finite')
        np.save(D/'trace.npy',out)
        np.save(D/'energy.npy',np.stack(curve))
        save(D/'source.json',dict(grid=digest(q),errors=errs,arms=ARMS))
        log('V',31,31)
def reference(tag,l):
    mod=upstream if tag=='large' else sym
    live,nom,_=route.changes(mod)
    key='norm' if tag=='large' else 'direct'
    take=lambda arm:route.pick(nom,mod,arm,l)
    return take('live'),take(key),take('wrong')
def tasks():
    for tag,mod,scores in route.readouts():
        for l in (5,20):
            y,d,r=reference(tag,l)
            yield tag+str(l),'V',y,d,r
            for mode,z in scores:
                truth=route.pick(ten(center(z)),mod,'live',l,True)
                yield tag+str(l),mode,truth,deriv(d),deriv(r)
def rowscores(out,frame,key,mode,label,a,yy,f,fx,d,r):
    first=fx['all'];result=armscore(yy,first,d,r,f)
    result['ablate']={k:fitstat(yy,first,v,f) for k,v in fx.items()}
    out.append(dict(frame=frame,key=key,mode=mode,metric=label,**{
        k:result['ablate'][k]['simple'][0] if k in fx else '' for k in VARS+['directSlope']},
        direct=result['simple'][0],wrong=result['roll']['simple'][0],joint=result['joint']))
    return result
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    tab=[];out=[];f=fam(q);rows=crosscheck(q)
    x=np.load(D/'trace.npy').astype(float)
    need(x.shape==(N,len(ARMS),256),'capture')
    errs=np.array(read(D/'source.json')['errors'])
    r=dict(jvp=float(errs[:,1].max()),replay=float(errs[:,2].max()))
    for m,(key,mode,y,d,rot) in enumerate(tasks()):
        pr=r.setdefault(key,{}).setdefault(mode,{})
        entries={'all':x[:,idx(key)]}
        if key=='large5':entries.update({v:x[:,idx(v)] for v in VARS[1:]})
        entries['directSlope']=x[:,idx(('direct' if key.startswith('large') else 'sum')+key.lstrip('largeod'))]
        if mode!='V':entries={k:deriv(v) for k,v in entries.items()}
        for i,frame in enumerate(FRAMES):
            sl=rowslice(i);ch=pr[frame]={}
            for label,fn in [('single',lambda z:z),('interaction',cross)]:
                fx={k:fn(z[sl]) for k,z in entries.items()}
                rot0=entries.get('spin',np.zeros_like(y))
                ch[label]=rowscores(out,frame,key,mode,label,i,fn(y[sl]),f,fx,fn(d[sl]),fn(rot0[sl]))
        for i,row in enumerate(rows):
            tab.append(dict(case=row['case_id'],key=key,mode=mode,
                  error=float(np.linalg.norm(y[i]-entries['all'][i])),direct=float(np.linalg.norm(y[i]-d[i]))))
        log('score',m+1,10)
    return r,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
