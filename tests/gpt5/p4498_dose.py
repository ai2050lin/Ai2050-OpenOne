"""B11 fixed-budget product removal, exact restoration and equal-projection tests."""
from p4498_base import *
from p4497_forecast import K
from contextlib import ExitStack
ROOT=BASE/'dose';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='34877750604757f45d2207cb0395c281e0b73f09b19fc5faa2413a845a32834e'
TEST=['joint','freeze','linear','dynamic','linearBack','dynamicBack','cutL','cutT','cutShiftL','cutShiftT',
      'restoreL','restoreT','restoreShiftL','restoreShiftT']
idx=TEST.index
def prior():prior98();checkmod(nm,PAR)
def design():
    return plan98(__file__,'dose','相同下投影幅度下，哪组单元更能消除和恢复 B11 对颜色的作用',
      '按一阶项选的单元较按二阶项选的单元，控制写入幅度后仍更接近整层作用，而且移除与补回应当同向。',
      '复用 P4497 名单。比较真实乘积互补干预和逐词片等范数的下投影方向。保留循环错位对照、原生和高精度读出。',
      'Known P4497 minus, 1024 each fixed IDs at B11. Replicate full, freeze, linear removal, '
      'dynamic removal and dynamic restoration against P4497 V and first 15 scores exactly. New '
      'linear restoration. Equal direction test with real BF16 down projections. Per token use the '
      'smaller of four lengths (Y-C_L, Y-C_T, A_L-F, A_T-F) for removal and restoration separately '
      'from same endpoints Y or F. Channel roll by one as equal norm control. Apply before common '
      'exogenous subtraction; keep BF16 upstream, natural terminal mass, two V paths only. Check '
      'realized relative aggregate dose ratio .98..1.02 and >=95% tokens within 5% per frame, '
      'else do not infer selectivity. Test full B11 effect y=Y-F; compare estimates Y-C and A-F. '
      'Primary advantage L over T after matching if L R>.30, gain>=.05 lower>0 over T and own roll '
      'on removal and restoration for both V and native ten, species-part contrast and single each '
      'wording. Also report raw and FP32 terminal only, cosine and applied strengths. Includes white '
      'in top candidate changes, no claim of truth. No weights modified. Family 4000 seed4475. '
      'CUDA 2700s disk 72MiB.',dict(arms=TEST,prior_native=PAR),[],True)
def generate(q):
    with np.load(sel.D/'units.npz') as z:
        sizes=panel(q)[1];ok0=np.arange(10)[None,:]<sizes[:,None]
        need(np.array_equal(sizes,z['sizes']),'sizes')
        ids=np.zeros((680,10,1+3*K),np.uint16)
        ids[ok0]=z['ids']
    def branch(t,old,layer,l,states,meta,row,col,valid,bins,mat,devpos,br):
        m=layer.mlp;doses=[];magnitude=[];stamp=[]
        if l<13:
            dev=[]
            def capture(_,args,out):dev.append(out)
            with m.register_forward_hook(capture):
                for j in range(DEV//8):states[j]=old.apply(layer,states[j],*meta[j])
            mu=mat@t.cat(dev)[devpos].float()
            del dev
        clean=t.cat(states[DEV//8:])
        masks=t.cat([u[0] for u in meta[DEV//8:]])
        ang=tuple(t.cat([u[1][i] for u in meta[DEV//8:]]) for i in range(2))
        for j in range(DEV//8,len(meta)):states[j]=old.apply(layer,states[j],*meta[j])
        if l==11:
            need(t.equal(valid,t.as_tensor(ok0,device='cuda')),'mask')
            need(t.equal(br,br[:1].expand_as(br)),'same before clamp')
        for start in range(0,len(row),8):
            sl=slice(start,start+8)
            which=row[sl]-DEV
            r,j=t.where(valid[sl]);c=col[sl][r,j]
            x=clean[which];mask=masks[which];rot=tuple(h[which] for h in ang)
            backup={}
            if l<13:
                def keep(name):
                    def grab(_,args,out):backup[name]=out[r,c]
                    return grab
                def remember(_,args):backup['z']=args[0][r,c]
                with ExitStack() as ctx:
                    if l==11:
                        ctx.enter_context(m.gate_proj.register_forward_hook(keep('gate')))
                        ctx.enter_context(m.up_proj.register_forward_hook(keep('up')))
                        ctx.enter_context(m.down_proj.register_forward_pre_hook(remember))
                    ctx.enter_context(m.register_forward_hook(keep('m')))
                    clean0=old.apply(layer,x,mask,rot)
                sub=.5*(backup['m'].float()-mu[bins[sl][r,j]])
                if l==11:
                    z=t.as_tensor(ids[sl][ok0[sl]].astype('int64'),device='cuda')
                    selections=dict(dynamic=z[:,1:1+K],linear=z[:,1+2*K:])
                    need(t.equal(m.act_fn(backup['gate'])*backup['up'],backup['z']),'native product')
                    stamp.append(t.stack([r+start,j],1))
            for i,key in enumerate(TEST if l>=11 else TEST[:1]):
                change=x.clone()
                if l>5:change[r,c]=br[i,sl][r,j]
                with ExitStack() as ctx:
                    if l==11:
                        def edit(_,args):
                            actual=args[0][r,c];nat=backup['z']
                            if key=='joint':backup['full']=actual
                            need(t.equal(actual,backup['full']),'baseline')
                            if key=='freeze':args[0][r,c]=nat
                            elif key in selections:
                                ix=selections[key]
                                args[0][r,c]=actual.scatter(1,ix,nat.gather(1,ix))
                            elif key.endswith('Back'):
                                ix=selections[key[:-4]]
                                args[0][r,c]=nat.scatter(1,ix,actual.gather(1,ix))
                        ctx.enter_context(m.down_proj.register_forward_pre_hook(edit))
                    if l<13:
                        def inject(_,args,out):
                            value=out[r,c].float()
                            if l==11 and i<6:backup[key]=value
                            if l==11 and i>=6:
                                if i==6:
                                    live,off=backup['joint'],backup['freeze']
                                    moves=t.stack([backup[k]-live for k in TEST[2:4]]+[backup[k]-off for k in TEST[4:6]])
                                    lengths=moves.norm(dim=-1,keepdim=True)
                                    target=lengths.min(0).values
                                    backup['target']=target
                                    backup['steps']=moves*(target/lengths.clamp_min(1e-20))
                                endpoint=backup['joint' if key.startswith('cut') else 'freeze']
                                pos=(0 if key.startswith('cut') else 2)+int(key.endswith('T'))
                                step=backup['steps'][pos]
                                if 'Shift' in key:step=step.roll(1,-1)
                                value=endpoint+step
                            out[r,c]=(value-sub).to(out.dtype)
                            if l==11 and i>=6:
                                end0=(endpoint-sub).to(out.dtype).float()
                                amt=(out[r,c].float()-end0).norm(dim=1)
                                magnitude.append(t.stack([backup['target'][:,0],step.norm(dim=1),amt],1))
                            if key=='joint':
                                real=value-out[r,c].float()
                                doses.append(t.stack([real.square().sum(),sub.square().sum()]))
                        ctx.enter_context(m.register_forward_hook(inject))
                    trial=old.apply(layer,change,mask,rot)
                br[i,sl][r,j]=trial[r,c]
        if l==10:br[1:].copy_(br[0:1].expand_as(br[1:]))
        if l==11:
            tag=t.cat(stamp).cpu().numpy()
            need(np.array_equal(tag,np.argwhere(ok0)),'order')
            mag=t.cat([t.stack(magnitude[j:j+8],1) for j in range(0,len(magnitude),8)]).cpu().numpy()
            np.savez(D/'matching.npz',token=tag,amount=mag)
        if doses:return t.stack(doses).cpu().numpy()
    return branch
@threadpool_limits.wrap(limits=3)
def run(q,s):
    with patch.multiple(pp,D=D,PAR=PAR,L=len(TEST)+2,BR=TEST,branch=generate(q)):
        pp.run(q,s)
def data():
    raw=np.load(D/'scores.npy')
    v=np.concatenate([np.load(D/f'd{l}.npy') for l in HEAD],-1).astype(float)
    keep=[0,1,2,3,5]
    ref=[nm.idx(k) for k in ['joint','freeze','linear','dynamic','rescue']]
    prev=np.concatenate([np.load(nm.D/f'd{l}.npy') for l in HEAD],-1)
    need(np.array_equal(v[:,keep],prev[:,ref]),'V parity')
    need(np.array_equal(raw[:,[0,1]+[2+i for i in keep],:15],
          np.load(nm.D/'scores.npy')[:,[0,1]+[2+i for i in ref],:15]),'score parity')
    need(np.array_equal(np.load(D/'doses.npy'),np.load(nm.D/'doses.npy')),'dose')
    def ten0(a):return ten(center(a[:,2:]))
    with np.load(D/'precision.npz') as z:
        return raw,dict(V=v,native=ten0(raw),tail32=ten0(z['tail32']))
def match(q):
    with np.load(D/'matching.npz') as z:
        a=z['amount'].astype(float);tag=z['token']
    need(np.array_equal(tag,np.argwhere(np.arange(10)[None,:]<panel(q)[1][:,None])),'order')
    need(np.isfinite(a).all() and np.allclose(a[:,:,0],a[:,:,1],rtol=.0001,atol=1e-7),'requested dose')
    rep={}
    valid=True
    for i,fr in enumerate(FRAMES):
        x=a[tag[:,0]//340==i];d=x[:,:,0];ap=x[:,:,2]
        strength=np.linalg.norm(ap,axis=0)/np.linalg.norm(d,axis=0)
        within=(np.abs(ap-d)<=.05*d).mean(0)
        rep[fr]=dict(ratios=strength.tolist(),within=within.tolist(),zero=int((d[:,0]==0).sum()))
        valid=bool(valid and np.max(abs(strength-1))<=.02 and within.min()>=.95 and d.min()>0)
    return dict(detail=rep,passed=valid)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    scores,observed=data();f=fam(q);tab=[];out=[]
    result=dict(dose=match(q))
    for i,(mode,arr) in enumerate(observed.items()):
        z=result[mode]={}
        for j,fr in enumerate(FRAMES):
            z[fr]={}
            for name,fn in [('single',lambda x:x),('interaction',cross)]:
                def get(k):return fn(arr[rowslice(j),idx(k)])
                y=get('joint')-get('freeze')
                r=z[fr][name]={}
                for key,kk,remove in [('rawCut',['linear','dynamic'],True),('rawBack',['linearBack','dynamicBack'],False),
                       ('cut',['cutL','cutT','cutShiftL','cutShiftT'],True),
                       ('restore',['restoreL','restoreT','restoreShiftL','restoreShiftT'],False)]:
                    x=[get('joint')-get(k) if remove else get(k)-get('freeze') for k in kk]
                    v=r[key]=fitstat(y,x[0],x[1],f)
                    v['cos']=[float(np.sum(w*y)/(np.linalg.norm(w)*np.linalg.norm(y))) for w in x[:2]]
                    if len(x)==4:
                        v['roll']=fitstat(y,x[0],x[2],f)
                        v['second']=fitstat(y,x[1],x[3],f)
                        v['joint']=bool(result['dose']['passed'] and v['R'][0]>.30 and v['passed'] and v['roll']['passed'])
                    out.append(dict(mode=mode,frame=fr,metric=name,action=key,L=v['R'][0],T=v['simple'][0],
                       gain=v['gain'][0],low=v['gain'][1],high=v['gain'][2],cosL=v['cos'][0],cosT=v['cos'][1],
                       shifted=v['roll']['simple'][0] if len(x)==4 else None,passed=v.get('joint')))
        log(mode,i+1,3)
    for i,row in enumerate(crosscheck(q)):
        top=scores[i,:,:11].argmax(-1)
        tab.append(dict(case=row['case_id'],**{k:q['design']['colors'][x] for k,x in zip(['clean','self']+TEST,top)}))
    return result,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
