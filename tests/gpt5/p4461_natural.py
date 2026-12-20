"""Pre-existing fields only. Single-prompt natural prediction, not a swap estimator."""
import traceback,time,os
import p4461_run as c
import p4460_address as z
from p4461_run import (np,Path,r,src,read,save,need,file_sha,digest,check_write,cap,host,parent,
  f64,margin,rms,validate_plan,runtime_identity,FRAME,NINE,HERE,t,m,g,a)
ROOT=c.ROOT/'natural'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
TRAIN=np.arange(1600,1792)
LAYERS=[20,23,27,30,33,34]
RULE=('Exposed P4455-7 data only. Can one natural state forecast B34 unit 9998 and raw white margin, '
 'without other-part activations, target logits or final scale? No explicit noun/part/order/frame at '
 'inference. Train on 24 distinct pilot food names, two original forms only. Use across 80 other names '
 'including new A B S. At second visible endpoint, following newline, and final, hs20 23 27 30 33 34, '
 'project RMS-normalized state through the 9 actual B34 up and gate rows. Ridge (reg 1 percent mean '
 'centered Gram diagonal with intercept) to natural product and M=max white minus max other token. '
 'Compare raw z read-through, calibrated scalar z alone, full RMS residual ridge, strongest single '
 'residual coordinate per output, endpoint embedding ridge and lengths, constant pilot means. '
 'Primary final hs33, secondary hs27: nine-feature forecast in each of 4 long frames and BOTH outputs '
 'must have RMSE <=.75 constant, <=.9 of lexical and length baselines, predict noun-specific part '
 'contrast with normalized error <=.75 (center only for scoring, per order, across names) and '
 '57 frozen white-pair differences <=.75 of zero-difference RMSE. Report all methods, A/B separate, '
 'short descriptive. Noun-bootstrap 2000 draws seed 4461. '
 'Independently forecast unwanted local row-update responses for all 41 archived 9998 directions, '
 'using their fixed BF16 effective row change and natural projected gate in ONE state, no tuning or '
 'new updates. Endpoints frozen by original P4460, compare against archived bf_score, not against real '
 'edited logits. No pilot fits on harm. Evaluate worst fitted-out leak (all rows 640+ minus targets, '
 'including 736 external guards). Report worst, opposite-part, top-1 row and noun match, error and false '
 'safety. Require >=50% correct worst noun and >=80% magnitudes within 25% at hs33 and no false safe. '
 'No extra forwards, no new blind holdout. Disk 1GiB, free RAM 6GiB, time 1200s. No upload.')

def design():
    p,q=r.design()
    need(file_sha(r.ROOT/'verification.json')==c.PRIOR,'P4460')
    rows=a.rows()
    need(rows[:1600]==q['cases'] and not ({v['noun'] for v in rows[:1600]}&{rows[i]['noun'] for i in TRAIN}),'split')
    scripts=p['analysis']['selection']['scripts'].copy()
    for f in [Path(__file__),HERE/'p4460_address.py',HERE/'p4461_run.py']:
        scripts[f.name]=file_sha(f)
    p.update(title='P4461 不借另一部位预报自然 9998、白色竞争与已冻结最坏旁损',
      objective='定位自然颜色读出与同色干扰预报需要的单题信息。',
      hypothesis='仅靠 hs33 末位投影九行能在所有长问法预测单物体差异及最坏干扰。',
      alternatives='只读出共同部位偏置、身份或长度，物名特有差异仍无预测力。',
      principle='用 24 个物名训练，独立计算 80 个物名每题的预测，再计同色差与去共享均值的部位差。',criteria=RULE,
      analysis=dict(method_version='p4461-natural-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
        selection=dict(parent=c.PRIOR,prompts=digest(rows),scripts=scripts,train=TRAIN.tolist(),
          white=file_sha(z.D/'white.npz'),environment=digest(runtime_identity())),
        required_artifact_roles=['case_results']))
    validate_plan(p)
    return p,q,rows

def norm(x):return x/np.sqrt(np.mean(x*x,axis=1,keepdims=True)+1e-6)

def ridge(x,y):
    t=x[TRAIN]
    xx=x-t.mean(0)
    yy=y[TRAIN].mean(0)
    gram=xx[TRAIN]@xx[TRAIN].T
    reg=np.mean(gram.diagonal())*.01
    if reg==0:return np.broadcast_to(yy,(len(x),len(yy))).copy()
    gram.flat[::len(gram)+1]+=reg
    return yy+(xx@xx[TRAIN].T)@np.linalg.solve(gram,y[TRAIN]-yy)

def single(x,y):
    xx=x[TRAIN]-x[TRAIN].mean(0)
    yy=y[TRAIN]-y[TRAIN].mean(0)
    f=abs(xx.T@yy)/np.maximum(1e-15,np.linalg.norm(xx,axis=0))[:,None]
    which=f.argmax(0)
    pred=np.column_stack([ridge(x[:,j:j+1],y[:,i:i+1])[:,0] for i,j in enumerate(which)])
    return pred,which.tolist()

def load(q):
    v=[]
    for path,sl in zip(a.FOLDERS,a.SLICES):
        with np.load(path/'base.npz') as f,np.load(path/'natural_b34.npz') as h:
            v.append(np.column_stack([f64(h['product'][0,sl,9998]),margin(f['raw'][sl],q)]))
    y=np.concatenate(v)
    with np.load(r.D/'weights.npz') as f:wu,wg=f['wu'],f['wg']
    with np.load(z.D/'white.npz') as f:
        truth=f['bf_score']
        ids=f['targets']
        new=f64(f['new'][0])
    up,_,_=z.weight_rows(q)
    # up rows in wu include the RMSNorm weight. Read the same weight to project the update.
    from safetensors import safe_open
    key='model.layers.34.post_attention_layernorm.weight'
    shard=read(parent.MDL/'model.safetensors.index.json')['weight_map'][key]
    need(file_sha(parent.MDL/shard)==q['snapshot']['hashes'][shard],'gamma')
    with safe_open(str(parent.MDL/shard),framework='pt',device='cpu') as f:gamma=f.get_tensor(key).double().numpy()
    need(np.array_equal(up*gamma,wu),'up')
    coef=read(z.D/'conclusion.json')['coefficients'][-1]
    return y,wu,wg,truth,ids,(new-up[-1])*gamma*coef

def paired(d):
    a1=d.reshape(80,2,2).transpose(0,2,1).reshape(160,2)
    ij=a.frozen.read_pairs()
    return a1[ij[:,0]]-a1[ij[:,1]]

def centered(d):
    x=d.reshape(80,2,2)
    j=x[:,:,1]-x[:,:,0]
    return j-j.mean(0)

def evaluate(y,pred,counts):
    table=[]
    for key,ix in FRAME.items():
        for metric,j in [('z',0),('M',1)]:
            actual=y[ix,j]
            err=pred['mean'][ix,j]-actual
            vv=err.reshape(80,4)
            baseline=rms(err)
            for method,v in pred.items():
                e=v[ix,j]-actual
                boot=np.sqrt((counts@np.sum(e.reshape(80,4)**2,axis=1))/(counts@np.sum(vv**2,axis=1)))
                low,high=np.quantile(boot,[.025,.975])
                table.append(dict(frame=key,metric=metric,method=method,rmse=rms(e),baseline=baseline,
                  relative=rms(e)/baseline,lo=float(low),hi=float(high),max_error=float(max(abs(e))),
                  part=rms(centered(e))/rms(centered(actual)),paired=rms(paired(e))/rms(paired(actual)),
                  NP=rms(e.reshape(80,2,2)[:,0]),PN=rms(e.reshape(80,2,2)[:,1])))
    return table

def harms(truth,guess,ids,rows):
    def at(x,valid):return int(np.argmax(np.where(valid,abs(x),-1)))
    results=[]
    for col,j in enumerate(ids):
        tgt=(a.T==j)
        same=(a.T==(j^1))
        out=np.arange(len(tgt))>=640
        valid=out&~tgt
        x,y=truth[:,col],guess[:,col]
        u,v=at(x,valid),at(y,valid)
        p=rows[(j//2)*8]
        results.append(dict(target=int(j),noun=p['noun'],role=int(j%2),
           actual_worst=rows[u]['case_id'],pred_worst=rows[v]['case_id'],
           actual_noun=rows[u]['noun'],pred_noun=rows[v]['noun'],
           leak=abs(x[u]),forecast=abs(y[v]),at_true=abs(y[u]),error=rms(x[valid]-y[valid]),
           min_target=x[tgt&out].min(),min_forecast=y[tgt&out].min(),
           opposite=abs(x[same&out]).max(),pred_opposite=abs(y[same&out]).max(),
           within=bool(abs(abs(y[v])/abs(x[u])-1)<=.25),match=rows[u]['noun']==rows[v]['noun'],
           exact=u==v,false_safe=bool((min(y[tgt&out])>=2 and abs(y[v])<=.1*min(y[tgt&out])) and
              (min(x[tgt&out])<2 or abs(x[u])>.1*min(x[tgt&out])))))
    return results

def compute(q,rows,first):
    start=time.monotonic()
    def log(i):
        s=time.monotonic()-start
        msg=f'{parent.now()} stage {i}/18 elapsed_s={s:.1f} ETA_s={s*(18-i)/max(1,i):.1f} free_GiB={min(parent.ram())/2**30:.1f}'
        print(msg,flush=True)
        if first:
            with (D/'output.log').open('a',encoding='utf8') as f:print(msg,file=f,flush=True)
        need(s<1200 and min(parent.ram())>=2*2**30,'guard')
        check_write(D,2**28)
    log(0)
    y,wu,wg,truth,ids,dw=load(q)
    constant=np.broadcast_to(y[TRAIN].mean(0),y.shape)
    sizes=np.array([[len(v['ids']),*v['pos']] for v in rows],float)
    with_states=a.raw('states_00.npz')
    lexical=f64(with_states[0,:,:2]).reshape(len(rows),-1)
    del with_states
    refs=dict(mean=constant,length=ridge(sizes,y),lex=ridge(lexical,y))
    del lexical
    records=[]
    guards=[]
    cases=[dict(case_id=v['case_id'],noun=v['noun'],order=v['order'],role=v['role'],
            z=float(y[i,0]),M=float(y[i,1])) for i,v in enumerate(rows[:1600])]
    all_pred=dict(truth=y,local_truth=truth,**refs)
    summary=[]
    coord={}
    counts=np.random.default_rng(4461).multinomial(80,[1/80]*80,2000)
    cache=None
    last=-1
    step=0
    for i in LAYERS:
        if i//8!=last:
            del cache
            cache=a.raw(f'states_{i//8*8:02d}.npz')
            last=i//8
        for k,position in enumerate(['second','newline','final'],1):
            v=norm(f64(cache[i%8,:,k]))
            up=v@wu.T
            gate=r.silu(v@wg.T)
            products=up*gate
            code=str(i)+'_'+position
            guess=(v@dw.T)*gate[:,[-1]]
            sparse,coord[code]=single(v,y)
            pred=dict(**refs,full=ridge(v,y),single=sparse,nine=ridge(products,y),one=ridge(products[:,[-1]],y))
            pred['raw']=pred['one'].copy()
            pred['raw'][:,0]=products[:,-1]
            # M has no raw single-unit definition; keep only z for this method.
            for name,value in pred.items():
                if name not in refs:all_pred[code+'_'+name]=value if name!='raw' else value[:,0]
                need(np.isfinite(value).all(),'predictions')
            all_pred[code+'_local']=guess
            table=[dict(layer=i,position=position,**row) for row in evaluate(y,pred,counts)
                   if row['method']!='raw' or row['metric']=='z']
            records.extend(table)
            err={(v['frame'],v['metric'],v['method']):v['rmse'] for v in table}
            test=[v for v in table if v['frame']!='S' and v['method']=='nine']
            def passes(v):
                return bool(max(v['relative'],v['paired'],v['part'])<=.75 and
                        v['rmse']<=.9*min(err[v['frame'],v['metric'],b] for b in ['lex','length']))
            leaks=[dict(layer=i,position=position,**v) for v in harms(truth,guess,ids,rows)]
            guards.extend(leaks)
            cnt={key:sum(int(v[key]) for v in leaks) for key in ('match','within','false_safe','exact')}
            summary.append(dict(layer=i,position=position,**cnt,harms=bool(cnt['match']>=21 and
                 cnt['within']>=33 and not cnt['false_safe']),passes=sum(passes(v) for v in test),
                 z=sum(passes(v) for v in test if v['metric']=='z'),M=sum(passes(v) for v in test if v['metric']=='M')))
            if position=='final':
                for j,v1 in enumerate(cases):
                    for tag in ['nine','full','one']:
                        v1[f'{code}_{tag}_z']=float(pred[tag][j,0])
                        v1[f'{code}_{tag}_M']=float(pred[tag][j,1])
            step+=1
            log(step)
    if first:
        np.savez(D/'predictions.npz',**all_pred)
        save(D/'coordinates.json',coord)
    with np.load(D/'predictions.npz') as f:
        need(set(f.files)==set(all_pred) and all(np.array_equal(f[k],v) for k,v in all_pred.items()),'predictions')
    need(read(D/'coordinates.json')==coord,'single')
    src.write_csv(D/'protection.csv',guards)
    src.write_csv(D/'performance.csv',records)
    src.write_csv(D/'summary.csv',summary)
    host.write(D,dict(summary=summary),cases,records,first)

def main(args):
    check_write(ROOT,2**30)
    p,q,rows=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    c.verify_data()
    need(min(parent.ram())>6*2**30 and src.inventory(z.D)==read(z.D/'index.json')['files'],'resource or identity')
    if args.action=='local':
        D.mkdir()
        os.environ['AI2050_TEST_WORK_DIR']=str(D)
        idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
        try:
            compute(q,rows,True)
            need(design()[0]==p,'drift')
            idx['state']='completed'
        except BaseException:
            idx.update(error=traceback.format_exc())
            raise
        finally:
            idx.update(end=parent.now(),files=src.inventory(D))
            save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==src.inventory(D),'artifacts')
    if args.action=='verify':compute(q,rows,False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
