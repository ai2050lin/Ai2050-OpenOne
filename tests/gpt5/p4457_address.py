"""Read-only P4455/6 fields. Can a detector for a food part transfer to another form?"""
import json,traceback
import p4456_basis as b
import p4456_run as host
from p4456_basis import (Path,BASE,prev,read,save,need,src,file_sha,np,cap,f64,margin,rms,color,check_write,
                        digest,runtime_identity,parent,validate_plan)

ROOT=BASE/'p4457'/'address'
D=ROOT/'local'
PF=ROOT/'preflight.json'
REG=1.e-6
PAIRS='ba7fd2609889af6eccb4cc5dc2455e95471186959e3a1a98df4264c44b15b4f8'
RULE=('Secondary exploratory reanalysis of exposed 640 P4455 food prompts, no new model access or edits. '
      'Use every name x part, select on form A with both orders, then evaluate B; reverse independently. '
      'Same 160 targets, each selected by an independent fixed scalar readout, no test-time metadata or labels. '
      'X is natural last-position raw representation. Score=K_all,train times inverse(K_train,train + '
      '1e-6 mean(diag(K_train,train)) I) times two positive training indicators. No centering or intercept. '
      'Linear kernel B33 product primary, B31..33 input and B34 input residuals, B33 and B34 native MLP inputs '
      'and products, B34 product excluding 9998, 9998 alone, hs0 last and mean of noun/part endpoint embeddings, '
      'single best B33 unit, quadratic Gram on B33 products as alternatives. A square of the fitted B33 '
      'linear response is a separate diagnostic nonlinear control, no extra fitting. '
      'For each direction require m=min over four target responses >0, h=max abs on all 636 guards <=.1*m. '
      'Report held-target, held guards, opposite part, same-colour and all leakage and weakest positive; '
      'do not infer feasibility of any actual weight update from positive scale test. '
      'Report two-way success in P4456 fixed 80 white pairs (deduplicate by unordered name/role), both targets '
      'in both frame transfers, separate stable group both strict white in all 4 wordings. Discovery priority '
      'only if >=50% joint success and >=12 stable unique pairs. '
      'Second endpoint: predict within-pair difference in actual 9998 knockout delta M, on fixed 80 old pairs, '
      'using only the opposite form and same order. Compare zero, P4455 z on that form, and kernel regressor '
      'trained on 24 discovery foods for cross-form delta using same kernels. Lambda for continuous fits=0.01 '
      'mean diagonal, training both form directions. Include measured opposite-form response as repeatability '
      'diagnostic only. Report overall and by frame; >=25% lower RMSE than zero each for primary B33. '
      'CPU <=600s and 256 MiB on disk. Original exposed data only, no registration or upload.')

def design():
    need(file_sha(b.D/'index.json')==PAIRS and file_sha(prev.D/'index.json')==b.PARENT,'reference')
    old=read(prev.PLAN)
    files=[Path(__file__).resolve(),*b.SCRIPTS]
    scripts={p.name:file_sha(p) for p in files}
    p=dict(old,title='P4457 同色物名跨问法的局部选择与实际关闭差异',
      hypothesis='B33 原生乘积允许跨问法读出单个物体部位并预报 9998 效应差异。',
      objective='检查同色双向保护的必要条件，防止把物名识别与事实改写混淆。',
      principle='固定线性核与单单元、非线性转换比较，严格按句式留一。',
      alternatives='只识别词元、部位或句式，近邻泄漏和低可复现的读出。',criteria=RULE,
      analysis=dict(method_version='p4457-guard-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
         selection=dict(scripts=scripts,parent=b.PARENT,pairs=PAIRS,runtime=digest(runtime_identity())),
         required_artifact_roles=['case_results']))
    need(validate_plan(old)[0]==validate_plan(p)[0],'acquisition')
    return p

def features():
    dirs=(prev.D/'discovery',prev.D/'evaluation')
    def state(j,positions):
        parts=[]
        for path in dirs:
            with np.load(path/f'states_{j//8*8:02d}.npz') as f:
                x=f64(f['states'][j%8])
                parts.append(x[:,positions].mean(1))
        return np.concatenate(parts)
    yield 'embed',state(0,[-1])
    yield 'words',state(0,[0,1])
    for j in range(31,35):yield f'hs{j}',state(j,[-1])
    for j in [33,34]:
        for field in ['input','product']:
            parts=[]
            for path in dirs:
                with np.load(path/f'natural_b{j}.npz') as f:parts.append(f64(f[field][0]))
            data=np.concatenate(parts)
            yield f'b{j}_{field}',data
            if j==34 and field=='product':
                yield 'unit9998',data[:,9998:9999]
                yield 'except9998',np.delete(data,9998,axis=1)

def solve(K,train,targets,reg):
    gram=K[np.ix_(train,train)]
    mu=float(gram.diagonal().mean())*reg
    need(mu>0,'empty kernel')
    gram.flat[::len(gram)+1]+=mu
    weights=np.linalg.solve(gram,targets)
    return K[:,train]@weights

def best_unit(X,ix,targets):
    a=X[ix]
    n,m=a.shape
    # Top three guards suffice because each positive class occupies two rows.
    best=np.argpartition(-abs(a),2,axis=0)[:3]
    columns=np.arange(m)
    order=np.argsort(-abs(a[best,columns]),axis=0)
    top=np.take_along_axis(best,order,axis=0)
    preds=[]
    units=[]
    for j in range(targets.shape[1]):
        label=targets[:,j].astype(bool)
        need(label.sum()==2,'two train positives')
        first=np.argmax(~label[top],axis=0)
        h=abs(a[top[first,columns],columns])
        p,q=a[label]
        val=np.where(p*q>0,np.minimum(abs(p),abs(q)),0.)
        ratio=val/np.maximum(h,1e-30)
        k=int(ratio.argmax())
        preds.append(X[:,k]*np.sign(p[k])/val[k] if val[k]>0 else np.zeros(len(X)))
        units.append(k)
    return np.stack(preds,axis=1),units

def assess(pred,t,forms,train,base,white):
    ix=t[:,None]==np.arange(pred.shape[1])
    positive=np.where(ix,pred,np.inf)
    guard=np.where(ix,0,abs(pred))
    m=positive.min(0)
    h=guard.max(0)
    opposite=np.where((t[:,None]^1)==np.arange(pred.shape[1]),guard,0).max(0)
    wh=np.where(base[:,None]==white,guard,0).max(0)
    test=forms!=train
    held=positive[test].min(0)
    tr=positive[~test].min(0)
    def ok(a,c):return (a>0)&(c<=.1*a)
    return dict(minimum=m,max_guard=h,fit_min=tr,fit_guard=guard[~test].max(0),held_min=held,
          held_guard=guard[test].max(0),opposite=opposite,white_guard=wh,worst=guard.argmax(0),
          fit=ok(tr,guard[~test].max(0)),passed=ok(m,h),opposite_only=ok(m,opposite))

def summarize(m,selected,stable):
    passed=m[0]['passed']&m[1]['passed']
    idx=np.array(selected)
    both=passed[idx].all(1)
    minimum=np.minimum(m[0]['minimum'],m[1]['minimum'])
    h=np.maximum(m[0]['max_guard'],m[1]['max_guard'])
    ratio=h[minimum>0]/minimum[minimum>0]
    return dict(train=[int(x['fit'].sum()) for x in m],directions=int(passed.sum()),
        two_way=int(both.sum()),pairs=len(idx),stable_pairs=int(stable.sum()),stable_hits=int(both[stable].sum()),
        min_positive=int((minimum>0).sum()),median_guard_ratio=float(np.median(ratio)) if len(ratio) else None,
        opposite_only=int((m[0]['opposite_only']&m[1]['opposite_only']).sum()),
        priority=bool(stable.sum()>=12 and both[stable].mean()>=.50))

def evaluate():
    q=prev.questions()
    rows=q['cases'][192:]
    n=len(rows)
    need(n==640 and read(b.D/'questions.json')['cases']==rows,'rows')
    t=np.array([(r['item']-24)*2+r['role'] for r in rows])
    forms=np.array([r['form'] for r in rows])
    need(np.array_equal(t,np.repeat(np.arange(80),8)*2+np.arange(n)%2) and
         np.array_equal(forms,(np.arange(n)//4)%2),'alignment')
    for i,r in enumerate(q['cases']):
        s=q['cases'][i^4]
        need(s['form']!=r['form'] and all(s[k]==r[k] for k in ['noun','role','order']),'cross-form')
    def effects(folder):
        with np.load(folder/'base.npz') as a,np.load(folder/'off.npz') as o:
            return margin(o['raw'].astype(float),q)-margin(a['raw'].astype(float),q),color(a['scores'],q),f64(a['product'])
    train,_,_=effects(prev.D/'discovery')
    actual,base,z=effects(prev.D/'evaluation')
    white=q['design']['colors'].index('white')
    ij=np.array(read(b.D/'conclusion.json')['pair_ids'])
    need(ij.shape==(80,2) and np.all(base[ij]==white),'pairs')
    a,bx=ij.T
    need(np.all(forms[a]==forms[bx]),'pair form')
    selected=sorted(set(tuple(sorted((int(t[i]),int(t[j])))) for i,j in ij))
    reliable=[bool((base[t==j]==white).all()) for j in range(160)]
    stable=np.array([reliable[x] and reliable[y] for x,y in selected])
    need(len(selected)>0,'empty pair sample')
    ids=np.arange(n)^4
    c,d=read(prev.D/'conclusion.json')['linear']
    forecast={'zero':np.zeros(n),'opposite_observed':actual[ids],'opposite_z':c-d*z[ids]}
    detail={}
    cases=[]
    predictions={}
    def evaluate_detector(key,model):
        checks=[]
        for form in (0,1):
            ix=np.flatnonzero(forms==form)
            labels=(t[ix,None]==np.arange(160)).astype(float)
            pred,units=model(form,ix,labels)
            need(pred.shape==(640,160) and np.isfinite(pred).all(),'output shape')
            scores=assess(pred,t,forms,form,base,white)
            for j in range(160):
                case=dict(method=key,fit_frame=form,target=j,noun=rows[j//2*8]['noun'],role=j%2,
                   stable_white=reliable[j],unit=units[j] if units else -1,worst_case=rows[int(scores['worst'][j])]['case_id'])
                case.update({k:v[j].item() for k,v in scores.items()})
                cases.append(case)
            predictions[key+'_'+str(form)]=pred
            checks.append(scores)
        detail[key]=summarize(checks,selected,stable)
        return {k:bool(checks[0]['passed'][k] and checks[1]['passed'][k]) for k in range(160)}
    passed={}
    for key,X in features():
        need(len(X)==832 and np.isfinite(X).all(),'X')
        K=X@X.T
        def analyze(method,K):
            def linear(f,ix,y):return solve(K[192:,192:],ix,y,REG),None
            passed[method]=evaluate_detector(method,linear)
            y=solve(K,np.arange(192),train[np.arange(192)^4],.01)
            forecast[method]=y[192:][ids]
        analyze(key,K)
        if key=='b33_product':
            passed['single33']=evaluate_detector('single33',lambda f,ix,y:best_unit(X[192:],ix,y))
            passed['square33']=evaluate_detector('square33',lambda f,ix,y:(predictions[key+'_'+str(f)]**2,None))
            analyze('kernel33',K*K)
    results=[]
    gap=actual[a]-actual[bx]
    effects_table={}
    for i,(j,k) in enumerate(ij):
        results.append(dict(first=rows[j]['case_id'],second=rows[k]['case_id'],target_frame=int(forms[j]),
                            first_input=rows[j^4]['case_id'],second_input=rows[k^4]['case_id'],actual=gap[i]))
    for key,est in forecast.items():
        v=est[a]-est[bx]
        err=v-gap
        effects_table[key]=[rms(err),rms(err[forms[a]==0]),rms(err[forms[a]==1])]
        for r,x in zip(results,v):r[key]=x
    joint=[]
    for ix,(i,j) in enumerate(selected):
        r=dict(first=i,second=j,A=rows[i//2*8]['noun'],B=rows[j//2*8]['noun'],role=i%2,stable=bool(stable[ix]))
        for method,v in passed.items():r[method]=v[i] and v[j]
        joint.append(r)
    vote=all(x<=.75*y for x,y in zip(effects_table['b33_product'],effects_table['zero']))
    return dict(methods=detail,stable_targets=sum(reliable),effects=effects_table,forecast_pass=vote,
        scope=RULE,frame_order=['all',0,1]),cases,results,joint,predictions

def audit(first):
    summary,cases,results,joint,predictions=evaluate()
    host.write(D,summary,cases,results,first)
    src.write_csv(D/'joint.csv',joint)
    if first:np.savez(D/'outputs.npz',**predictions)
    with np.load(D/'outputs.npz') as f:
        need(set(predictions)==set(f.files) and all(np.allclose(f[k],v,rtol=1e-10,atol=1e-12) for k,v in predictions.items()),'scalar outputs')

def main(args):
    check_write(ROOT,256*2**20)
    plan=design()
    if args.action=='check':return host.preflight(plan,ROOT,args.token_file)
    host.reviewed(plan,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    need(src.inventory(b.D)==read(b.D/'index.json')['files'],'pairs inventory')
    if args.action=='local':
        D.mkdir()
        idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
        try:
            audit(True)
            need(plan==design(),'drift')
            idx['state']='completed'
        except BaseException:
            idx['error']=traceback.format_exc()
            raise
        finally:
            idx.update(end=parent.now(),files=src.inventory(D))
            save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and src.inventory(D)==idx['files'],'inventory')
    audit(False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
