"""Natural B11 full signed values at all 3878 unique name tokens, no imposed colors."""
from p4498_base import *
ROOT=BASE/'signed';D=ROOT/'local';PF=ROOT/'preflight.json'
def prior():prior98()
def design():
    plan,q,s=plan98(__file__,'signed','B11 自然门乘积的正负方向能否识别同色近邻的异名',
      '真实异名可由自然整段带符号的门乘积识别，且其下投影保留这种优势。',
      '按前缀去重，保存完整乘积及下投影。对比绝对值、嵌入、末词片、原二阶名单和词形。跨科中心化。',
      'P4497 identifiers and known 85 same-flower genera. Natural BF16 Qwen3-14B. No injected inputs. '
      'Use earlier embedding vectors; require identical mean, input tokens and product recomputation '
      'at each actual token and both copies before part appears. Signed means vs unsigned mean of '
      'absolute products, last alone, down mean and absolute down. Unit normalize then center per '
      'name type and frame with other families, normalize again. Cosine rank true other name vs sibling '
      'other name. Also report assignment by total and strict all eight directions and frames. Each '
      'of signed product and down requires per-name >=.65 and gain >=.05 lower>0 vs unsigned, '
      'embedding, raw spelling cosine and P4497 set, and strict>=.50. A separate 170-way retrieval, '
      'no shared tokens across either of the names, strict equal length within genus, and flower '
      'correct subset for diagnostics. No learning from match labels. Exposed not blind. Family '
      'bootstrap4000 seed4475. CUDA 2700s disk192MiB.',
      dict(block=11,form='natural'),[],True,True)
    plan['acquisition']['capture'].update(layers=list(range(13)),targets=[],
          boundary='B11 all name tokens before and after down_proj; earlier B28 and B30 only in later analysis')
    validate_plan(plan);return plan,q,s
@threadpool_limits.wrap(limits=3)
def run(q,s):
    t,old,log=wide.runner(D)
    rows,ix,sizes,tok=flatnames(q)
    features,_=bank98(q)
    save(D/'source.json',dict(grid=digest(q),parent=REF98,tokens=int(sizes.sum())))
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        states,meta,row,col,valid,bins,angles,mat,devpos,h=tr95.setup(t,old,net,q)
        def take(y):return t.cat(y)[row[:,None],col][valid]
        e=take(states).float().cpu().numpy().astype(float)
        need(np.array_equal(pool98(e,sizes),features['embed']),'embedding')
        zlist=[];dlist=[]
        for l in range(12):
            with net.block(l) as layer:
                if l<11:
                    tr95.clean(t,old,layer,states,meta,False)
                else:
                    m=layer.mlp
                    need(m.down_proj.bias is None,'bias')
                    for j in range(DEV//8,len(states)):
                        r,jj=t.where(valid[(j-DEV//8)*4:(j-DEV//8+1)*4])
                        c=col[(j-DEV//8)*4+r,jj]
                        box={}
                        def grab(key):
                            def hook(_,args,out):
                                box[key]=out[r,c]
                                if key=='down':
                                    box['z']=args[0][r,c]
                                    need(t.equal(out[r,c],out[r+4,c]) and t.equal(box['z'],args[0][r+4,c]),'causal prefix')
                            return hook
                        with ExitStack() as ctx:
                            for k,mod in [('g',m.gate_proj),('u',m.up_proj),('down',m.down_proj)]:
                                ctx.enter_context(mod.register_forward_hook(grab(k)))
                            old.apply(layer,states[j],*meta[j])
                        need(t.equal(box['z'],m.act_fn(box['g'])*box['u']),'signed product')
                        zlist.append(box['z']);dlist.append(box['down'])
            log('B'+str(l),l+1,13)
        z,d=t.cat(zlist),t.cat(dlist)
        need(len(z)==len(d)==sizes.sum() and z.shape[-1]==17408,'cells')
        np.save(D/'products.npy',old.bits(z));np.save(D/'down.npy',old.bits(d))
        log('stored',13,13)
def vectors(q):
    rows,ix,sizes,tok=flatnames(q)
    common,k=bank98(q)
    for key,x in common.items():yield key,x
    for tag,file in [('product','products'),('down','down')]:
        x=f64(np.load(D/(file+'.npy')))
        need(len(x)==sizes.sum() and np.isfinite(x).all(),'field')
        yield tag,pool98(x,sizes)
        yield tag+'Abs',pool98(np.abs(x),sizes)
        yield tag+'End',x[sizes.cumsum()-1]
def masks(q):
    rows,ix,sizes,tok=flatnames(q)
    need(np.array_equal(np.asarray(ix).reshape(-1,8)[:,:4].ravel(),np.arange(680)),'route')
    correct=[u['correct'] for u in lines(identity97.D)]
    good=np.asarray(correct).reshape(2,85,4).all((0,2))
    noOverlap=np.array([not (set(tok[i]+tok[i+2]) & set(tok[i+1]+tok[i+3])) for i in range(0,340,4)])
    n=sizes.reshape(2,85,2,2)
    same=(n[:,:,0]==n[:,:,1]).all((0,2))
    return dict(clear=noOverlap,matched=same,known=good)
def outcomes(q,margins,controls):
    out=[];rep={};sub=masks(q)
    rep['cohorts']={k:int(a.sum()) for k,a in sub.items()}
    for k,m in margins.items():
        y=win98(m).reshape(2,85,4)
        strict=(y==1).all((0,2))
        z=rep[k]=dict(strict=int(strict.sum()))
        tests=controls.get(k,[])
        passed=bool(tests and strict.mean()>=.50)
        for i,fr in enumerate(FRAMES):
            acc=cluster(q,y[i])
            gain={c:cluster(q,y[i]-win98(margins[c]).reshape(2,85,4)[i]) for c in tests}
            cohort={g:float(y[i,a].mean()) if a.any() else None for g,a in sub.items()}
            assign=win98(m.reshape(2,85,4)[i].sum(1)).sum()
            z[fr]=dict(acc=acc,assignment=float(assign),gain=gain,cohort=cohort)
            passed=passed and acc[0]>=.65 and all(v[0]>=.05 and v[1]>0 for v in gain.values())
            out.append(dict(method=k,frame=fr,accuracy=acc[0],lo=acc[1],hi=acc[2],assignment=float(assign),strict=z['strict'],**cohort))
        z['passed']=bool(passed)
    return rep,out
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    m={};all170={};ids=np.arange(680)
    names0=names(q)
    old=lines(identity97.D)
    need([v['case'] for v in old]==[x['case_id'] for x in names0],'order')
    m['set']=np.array([v['alias_sets']-v['falseAlias_sets'] for v in old])
    for key,x in vectors(q):
        z=unit0(x) if key=='spell' else normframe(x,q)
        m[key]=margin(z)
        res=[]
        for y in np.split(z,2):
            a=y[::2]@y[1::2].T
            res.append([int((np.diag(v)>np.max(np.where(np.eye(170),-2.,v),axis=1)).sum()) for v in (a,a.T)])
        all170[key]=res
    rep,out=outcomes(q,m,{k:[k+'Abs','embed','spell','set'] for k in ['product','down']})
    rep.update(top=all170)
    tab=[dict(case=v['case_id'],**{k:float(z[i]) for k,z in m.items()}) for i,v in enumerate(names0)]
    return rep,tab,out
if __name__=='__main__':wide.launch(ROOT,design,run,score,prior,True)
