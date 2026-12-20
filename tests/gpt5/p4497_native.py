"""Native B11 product clamps and complementary restoration. Preselected names only."""
from p4497_base import *
import p4497_forecast as pred,p4497_dense as good
from p4497_forecast import K,U
TRANSFER=['frame','sibling','alias','falseAlias']
TEST=pred.TEST+TRANSFER
from unittest.mock import patch
from contextlib import ExitStack
ROOT=BASE/'native';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='61e70706e2a39bd029eee49871e19ec9dee61b6afaadc81fb503fd1e80b4d552'
idx=TEST.index
def prior():good.prior();checkmod(good,PAR)
def design():
    plan,q,s=plan97(__file__,'native','B11 名称位置真实固定与互补救援能否解释颜色变化',
      '在同一名字受扰时，预选动态单元能同时比匹配对照更强地去掉与恢复 B11 对颜色读取的作用，并且可预测。',
      'P4497 预报已封存。原生 BF16 调用指定投影。B11 全固定和未固定之差作参照，互补干预和预报另计。',
      'Same exposed items P4495 minus B5..12. Name span only B11. Compare perturbed vs clean products '
      'with inherited dose and remaining layers free. Terminal two V paths only, adjacent held. Verify '
      'P4495 all nominal V and first 15 scores exactly. Use P4497 forecast token sets (fixed, dynamic, '
      'matched, linear, 7112 or near). Verify same pre B11, clamp and restoration complementary in '
      'product squared differences. Primary removal full - clamped, rescue restored - freeze vs '
      'y=full - all frozen at B11. Require matched balance pass; both R>.30, gain>=.10 lower>0 '
      'over matched, and dynamic removal gain>=.05 lower>0 over static and linear to claim selector '
      'advantage, single and crossed, V and native ten on each wording. Individual 7112 material '
      'if both relative squared effect lower>.01 vs all B11 and excess lower>0 vs near on V and native. '
      'Predict each intervention minus live via frozen finite model and clean J (not using actual '
      'intervened outputs), R>.10 gain>=.05 lower>0 over zero and rolled prediction. Report native vs '
      'tail32, per-unit replaced energy, per-name and example profile 304/305. Candidate eleven-way '
      'switches are descriptive. Secondary transfer: use fixed predicted second-order sets from '
      'other frame same name, sibling same name type, same species alias or sibling alias. '
      'Map token centers by relative length floor((j+.5)*source_size/target_size). Accept cross-name '
      'identity only if alias improves removal R over sibling alias by >=.05 lower>0, R>.10 on '
      'single/cross and V/native on both forms. Same-frame exact selection vs sibling and cross-frame '
      'vs sibling same test. No independent numeric forecast on transferred selectors. Changes'
      ' are descriptive and not gold. No editing. 4000 family draws seed4475. CUDA 2700s 72MiB.',
      dict(parent_forecast=PAR,arms=TEST,unit=U,K=K),['p4497_precision.py','p4497_pool.py','p4497_forecast.py','p4497_dense.py','p4494_verify.py'],True)
    plan['acquisition']['capture'].update(targets=['B11/U7112','B28/H6','B30/H5'])
    validate_plan(plan);return plan,q,s
def generate(q):
    with np.load(pred.D/'units.npz') as z:
        sizes=panel(q)[1];ok0=np.arange(10)[None,:]<sizes[:,None]
        need(np.array_equal(sizes,z['sizes']),'sizes')
        ids=np.zeros((680,10,1+3*K),np.uint16)
        ids[ok0]=z['ids']
        fixed=z['fixed']
    # Remap only unit indices. All signals remain those of the recipient.
    ix=np.arange(len(sizes))
    source={'frame':(ix+340)%680,'sibling':ix^2,'alias':ix^1,'falseAlias':ix^3}
    rows=names(q)
    for k,v in source.items():
        for a,c in enumerate(v):
            need((rows[a]['taxon']==rows[c]['taxon'])==(k in ['alias','frame']),'species')
            need((rows[a]['name']==rows[c]['name'])==(k in ['sibling','frame']),'name type')
            need(rows[a]['genus']==rows[c]['genus'],'genus')
            if k=='frame':need(rows[a]['noun']==rows[c]['noun'] and sizes[a]==sizes[c],'frame')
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
                    selections=dict(one=t.full_like(z[:,:1],U),near=z[:,:1],dynamic=z[:,1:1+K],
                        matched=z[:,1+K:1+2*K],linear=z[:,1+2*K:],shared=t.as_tensor(fixed,device='cuda').expand(len(r),-1))
                    unit,loc=np.where(ok0[sl])
                    for key,donor in source.items():
                        a=donor[sl][unit]
                        pos=((2*loc+1)*sizes[a])//(2*sizes[sl][unit])
                        selections[key]=t.as_tensor(ids[a,pos,1:1+K].astype('int64'),device='cuda')
                    need(t.equal(m.act_fn(backup['gate'])*backup['up'],backup['z']),'native product')
                    stamp.append(t.stack([r+start,j],1))
            for i,key in enumerate(TEST if l>=11 else TEST[:1]):
                change=x.clone()
                if l>5:change[r,c]=br[i,sl][r,j]
                with ExitStack() as ctx:
                    if l==11:
                        def clamp(_,args,out):
                            sel=selections['dynamic']
                            out[r,c]=out[r,c].scatter(1,sel,backup[key].gather(1,sel))
                        def edit(_,args):
                            real=args[0][r,c];nat=backup['z']
                            if key=='joint':backup['full']=real
                            if key in ('gate','up'):
                                sel=selections['dynamic']
                                need(t.equal(real.scatter(1,sel,0.),backup['full'].scatter(1,sel,0.)),'gate support')
                            else:need(t.equal(real,backup['full']),'same input')
                            if key in selections:
                                sel=selections[key]
                                real=real.scatter(1,sel,nat.gather(1,sel))
                            elif key=='freeze':real=nat
                            elif key in ('rescue','sham'):
                                sel=selections['dynamic' if key=='rescue' else 'matched']
                                real=nat.scatter(1,sel,real.gather(1,sel))
                            args[0][r,c]=real
                            backup['after']=real
                        if key in ('gate','up'):
                            mod=m.gate_proj if key=='gate' else m.up_proj
                            ctx.enter_context(mod.register_forward_hook(clamp))
                        ctx.enter_context(m.down_proj.register_forward_pre_hook(edit))
                    if l<13:
                        def inject(_,args,out):
                            value=out[r,c].float()
                            if l==11:
                                if key=='joint':backup['live']=value
                                def norm2(u,v):return (u.float()-v.float()).square().sum(-1)
                                magnitude.append(t.stack([norm2(backup['after'],backup['full']),
                                      norm2(value,backup['live']),norm2(value,backup['m'])],1))
                            out[r,c]=(value-sub).to(out.dtype)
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
            mag=t.cat([t.stack(magnitude[j:j+len(TEST)],1) for j in range(0,len(magnitude),len(TEST))]).cpu().numpy()
            np.savez(D/'clamp.npz',token=tag,squared=mag)
        if doses:return t.stack(doses).cpu().numpy()
    return branch
@threadpool_limits.wrap(limits=3)
def run(q,s):
    # Keep the same terminal arithmetic and pin scheme. All patched globals are local to this process.
    with patch.multiple(pp,D=D,PAR=PAR,L=len(TEST)+2,BR=TEST,branch=generate(q)):
        pp.run(q,s)
def raw():
    v=np.concatenate([np.load(D/f'd{l}.npy') for l in HEAD],-1).astype(float)
    raw=np.load(D/'scores.npy')
    need(np.array_equal(raw[:,:3,:15],np.load(pp.D/'scores.npy')[:,:3,:15]),'natural and full')
    need(np.array_equal(v[:,0],pp.observations()[1][:,0]),'nominal V')
    need(np.array_equal(np.load(D/'doses.npy'),np.load(pp.D/'doses.npy')[:,:,0]),'dose')
    def y(x):return ten(center(x))[:,2:]
    with np.load(D/'precision.npz') as z:
        data=dict(V=v,native=y(raw),tail32=y(z['tail32']),score32=y(z['score32']))
    return raw[:,:,:11],data
def quality(q):
    with np.load(D/'clamp.npz') as z:
        mag=z['squared'].astype(float);ids=z['token']
    clean=mag[:,idx('freeze'),0]
    need(np.isfinite(mag).all() and (mag[:,0,0]==0).all() and np.all(mag[:,idx('freeze'),2]==0),'clean')
    for key,k in [('rescue','dynamic'),('sham','matched')]:
        diff=mag[:,idx(key),0]+mag[:,idx(k),0]-clean
        need(np.linalg.norm(diff)<1e-5*np.linalg.norm(clean),'partition')
    need(np.array_equal(ids,np.argwhere(np.arange(10)[None,:]<panel(q)[1][:,None])),'ids')
    total=mag.sum(0)
    return {key:(total[i,:2]/total[idx('freeze'),:2]).tolist() for i,key in enumerate(TEST)}
def display(q,hues):
    a=hues.argmax(-1);colors=q['design']['colors']
    rows=crosscheck(q);tab=[]
    for i,row in enumerate(rows):
        tab.append(dict(case=row['case_id'],noun=row['noun'],family=row['family'],
              **{key:colors[k] for key,k in zip(['clean','self']+TEST,a[i])}))
    return tab
def energy(x):return (flat(x)**2).sum(1)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    scores,obs=raw()
    log=cpu_log(D) if first else lambda *a:None
    f=fam(q);J=ft.fixedJ()
    tab=display(q,scores);out=[]
    pred0=np.load(pred.D/'estimate.npy')[:,:len(pred.TEST)].astype(float)
    balanced=read(good.D/'conclusion.json')['balance']['passed']
    report=dict(balance=balanced,energies=quality(q),example=[tab[k] for k in [1281,1283,1285,1287]])
    for j,(mode,arr) in enumerate(obs.items()):
        z=report[mode]={}
        for i,fr in enumerate(FRAMES):
            panel0=z[fr]={};sl=rowslice(i)
            for metric,func in [('single',lambda u:u),('interaction',cross)]:
                def get(k):return func(arr[sl,idx(k)])
                live=get('joint');frozen=get('freeze')
                total=live-frozen;den=energy(total)
                pieces={k:live-get(k) for k in TEST}
                a=panel0[metric]={}
                for k in TEST[1:]:
                    target=-pieces[k]
                    forecast=None
                    if k not in TRANSFER:
                        p=pred0[:,idx(k)]-pred0[:,0]
                        if mode!='V':p=J(p)
                        guess=func(p[sl])
                        forecast=armscore(target,guess,guess*0,np.roll(guess,1,-1),f)
                    rescue=k in ['rescue','sham']
                    impact=get(k)-frozen if rescue else pieces[k]
                    alt=get('sham')-frozen if rescue else pieces['near' if k=='one' else 'matched']
                    if k=='alias':alt=pieces['falseAlias']
                    if k=='frame':alt=pieces['sibling']
                    rr=fitstat(total,impact,alt,f)
                    strength=ratio(energy(impact),den,f)
                    gain=ratio(energy(impact)-energy(alt),den,f)
                    win=balanced and rr['R'][0]>.30 and rr['gain'][0]>=.10 and rr['gain'][1]>0
                    r=a[k]=dict(recovery=rr,energy=strength,extra=gain,prediction=forecast)
                    if k=='dynamic':
                        r['alternatives']=other={c:fitstat(total,impact,pieces[c],f) for c in ['shared','linear','sibling']}
                        win=win and all(other[key]['gain'][0]>=.05 and other[key]['gain'][1]>0 for key in ['shared','linear'])
                    if k=='one':win=strength[1]>.01 and gain[1]>0
                    r['win']=bool(win) if k in ['dynamic','rescue','one'] else None
                    if k in ('alias','frame'):r['win']=bool(rr['passed'])
                    out.append(dict(mode=mode,frame=fr,metric=metric,arm=k,energy=strength[0],excess=gain[0],
                               recovered=rr['R'][0],gain=rr['gain'][0],lower=rr['gain'][1],passEffect=r['win'],
                               forecast=forecast['R'][0] if forecast else None,forecastLow=forecast['R'][1] if forecast else None,passPred=forecast['joint'] if forecast else None))
        log(mode,j+1,len(obs))
    return report,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
