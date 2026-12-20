"""Target-conditioned local feasibility screen. Distinct low-rank up-row changes, no model write."""
import traceback
import p4460_run as r
from p4460_run import (np,Path,m,t,a,CPU as OLD,src,read,save,need,file_sha,digest,check_write,cap,host,parent,
   f64,rms,validate_plan,runtime_identity,FRAME,NINE,HERE)
ROOT=r.ROOT/'addresses'
D=ROOT/'local'
PF=ROOT/'preflight.json'
REF='75026c867b5e31696523a4f5513f6134c74b9d4b4b49cce6de3eca81b5880ab5'
METHODS={'white':[8],'brown':[7],'both':[7,8],'nine':list(range(9))}
RULE=('Use natural B34 post-norm inputs and SiLU gates, not transplanted products. Local finite-weight calculation '
 'only, not model output. Can target-specific changes of B34 up rows isolate same-white objects? '
 'For each of 41 endpoints of 57 same-part pairs, independently fit 4 logit units toward brown vs white '
 'on old 640 (both forms and orders), 0 for all others. Same baseline, distinct parameters for A and B. '
 'No lookup, order or colour at inference. Minimum norm ridge, lambda=1e-6 of mean Gram diagonal, fixed '
 'common scale from 24 discovery names; coefficient means of brown and white tokens. True native up-row '
 'deltas rounded to BF16. Predict both continuous local scores and delta via BF16 weights and local '
 'dot/requantized product from stored fixed inputs; no downstream pass. Compare 9998, 15391, two and nine, '
 'plus uniform score +4. Negative controls: enlarged 24 pilot foods and 256 bird rows, other objects, '
 'opposite part. Local pass requires min target >=2, worst other absolute response <=10 percent of minimum, '
 'also norm of the change written by those columns under same criterion for strict pass; both directions '
 'and both continuous and BF16 screens required, each long frame plus originals plus guards. Require >=29/57 '
 'including >=half still-white, and pooled union of long forms for progression; short descriptive only. '
 'Use only as a filter; do not infer a weight edit, independence or impossibility. CPU budget 900s and '
 '8GiB free RAM; disk 2GiB; no new forward or remote registration.')

def design():
    p,q=r.design()
    need(file_sha(r.D/'index.json')==REF,'previous')
    rows=a.rows()
    pairs=a.frozen.read_pairs()
    need(pairs.shape==(57,2) and len(np.unique(pairs))==41,'pairs')
    scripts=p['analysis']['selection']['scripts'].copy()
    scripts[Path(__file__).name]=file_sha(Path(__file__))
    p.update(title='P4460 两个独立目标的上投影行参数变化与拟合外保护',
        objective='排除共用一个干预导致的双向保护冲突，检验九项上游静态行修改的可分性。',
        hypothesis='分别求两个目标的行变化可以做到旧题和新问法共同选择。',
        alternatives='同物另一部位、其他白色、词形和量化偏差。',criteria=RULE,
        principle='门值固定时上投影写入为线性映射，比较单行、双行、九行和统一调分。',
        analysis=dict(method_version='p4460-local-up-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
          selection=dict(parent=REF,pairs=digest(pairs.tolist()),sources=digest(rows),scripts=scripts,
                         environment=digest(runtime_identity()),methods=METHODS),
          required_artifact_roles=['case_results']))
    validate_plan(p)
    return p,rows,pairs

def weight_rows(q):
    from safetensors import safe_open
    import torch
    index=read(parent.MDL/'model.safetensors.index.json')['weight_map']
    hashes={}
    def pick(proj):
        key='model.layers.34.mlp.'+proj+'_proj.weight'
        name=index[key]
        hashes[name]=file_sha(parent.MDL/name)
        need(hashes[name]==q['snapshot']['hashes'][name],'shard')
        with safe_open(str(parent.MDL/name),framework='pt',device='cpu') as fp:
            w=fp.get_tensor(key)
            need(w.dtype==torch.bfloat16,'BF16')
            return (w.T if proj=='down' else w)[NINE].double().numpy()
    return pick('up'),pick('down'),hashes

def fields():
    parts=[]
    for folder,sl in zip(a.FOLDERS,a.SLICES):
        with np.load(folder/'natural_b34.npz') as f:
            parts.append({k:f64(f[k][0][sl] if k=='input' else f[k][0][sl][:,NINE]) for k in ['input','gate','up','product']})
    out={k:np.concatenate([v[k] for v in parts]) for k in parts[0]}
    need(out['input'].shape==(2336,5120) and np.array_equal(f64(cap.to_bits(out['gate']*out['up'])),out['product']),'native')
    return out

def rounded(x):return f64(cap.to_bits(x))

def solve(x,v,target):
    n=len(target)
    gram=(x[:n]@x[:n].T)*(v[:n]@v[:n].T)
    gram.flat[::n+1]+=1e-6*np.mean(np.diag(gram))
    alpha=np.linalg.solve(gram,target)
    return np.stack([(v[:n,i,None]*alpha).T@x[:n] for i in range(v.shape[1])])

def write_norm(product,down):
    gram=down@down.T
    return np.sqrt(np.maximum(0.,np.sum((product@gram)*product,axis=-1)))

def local(data,up,down,coef,ix,target):
    x=data['input']
    gate=data['gate'][:,ix]
    coeff=coef[ix]
    delta=solve(x,gate*coeff,target)
    w=up[ix]
    new=rounded(w[:,None,:]+delta)
    base=rounded(rounded(x@w.T)*gate)
    # Hold inputs and gate fixed; compare two equally rounded local operations. No hidden state downstream.
    direct=np.stack([x@u.T for u in delta],axis=-1)*gate[:,None,:]
    after=rounded(np.stack([x@u.T for u in new],axis=-1))
    quant=rounded(after*gate[:,None,:])-base[:,None,:]
    return dict(delta=delta,new=cap.to_bits(new),float_score=direct@coeff,float_norm=write_norm(direct,down[ix]),
        bf_score=quant@coeff,bf_norm=write_norm(quant,down[ix]))

def stats(score,norm,pos):
    weakest=np.min(score[pos])
    wrong=np.max(np.abs(score[~pos]))
    signal=np.min(norm[pos])
    noise=np.max(norm[~pos])
    passed=bool(weakest>=2 and wrong<=.1*weakest)
    return float(weakest),float(wrong),float(signal),float(noise),passed,passed and bool(signal>0 and noise<=.1*signal)

def assess(data,ids,rows,lab,pairs):
    summary=[]
    details=[]
    tab=[]
    for label,extra,guard in [('train',[],[]),('old',[],np.r_[1600:1792,2080:2336]),
      *[(k,z,np.r_[1600:1792,a.PILOT[k],2080:2336]) for k,z in a.INDICES.items()],
      ('long',np.r_[a.INDICES['A'],a.INDICES['B']],np.r_[1600:1792,a.PILOT['A'],a.PILOT['B'],2080:2336]),
      ('all',np.arange(640,1600),np.arange(1600,2336))]:
        core=np.concatenate([np.arange(640),np.asarray(extra,int)])
        guard=np.asarray(guard,int)
        ix=np.concatenate([core,guard])
        choices=np.searchsorted(ids,pairs)
        stable=np.array([(lab[core][a.T[core]==j]=='white').all() for j in ids])[choices].all(1)
        for method,v in data.items():
            cols={k:[] for k in ['float_score','bf_score','float_strict','bf_strict','core','same','others','pilot','birds']}
            for i,j in enumerate(ids):
                item=rows[8*(j//2)]
                kpos=a.T[ix]==j
                row=dict(panel=label,method=method,target=int(j),noun=item['noun'],role=int(j%2))
                for model in ['float','bf']:
                    d=v[model+'_score'][ix,i]
                    n=v[model+'_norm'][ix,i]
                    vals=stats(d,n,kpos)
                    for key,value in zip(['min','worst','minnorm','worstnorm','score','strict'],vals):
                        row[model+'_'+key]=value
                    cols[model+'_score'].append(vals[4])
                    cols[model+'_strict'].append(vals[5])
                greatest=ix[np.where(~kpos,abs(d),-1).argmax()]
                row['worst_case']=rows[greatest]['case_id']
                row['worst_noun']=rows[greatest]['noun']
                for tag,mask in [('core',(ix<1600)&~kpos),('same',a.T[ix]==(j^1)),
                          ('others',(ix<1600)&~kpos&(a.T[ix]!=(j^1))),('pilot',(ix>=1600)&(ix<2080)),('birds',ix>=2080)]:
                    h=float(np.max(abs(d[mask]),initial=0))
                    row[tag]=h
                    cols[tag].append(row['bf_min']>=2 and h<=.1*row['bf_min'])
                if method=='uniform':
                    for name in ('float_minnorm','float_worstnorm','bf_minnorm','bf_worstnorm'):
                        row[name]=None
                details.append(row)
            flags={k:np.array(b)[choices].all(1) for k,b in cols.items()}
            flags['joint']=flags['float_strict']&flags['bf_strict']
            summary.append(dict(panel=label,method=method,n=len(ix),stable=int(stable.sum()),
                **{k:int(v.sum()) for k,v in flags.items()},stable_pass=int((stable&flags['joint']).sum())))
            for u,(j,k) in enumerate(pairs):
                tab.append(dict(panel=label,method=method,A=int(j),B=int(k),stable=bool(stable[u]),
                      **{key:bool(w[u]) for key,w in flags.items()}))
    src.write_csv(D/'summary.csv',summary)
    passed=all(z['joint']>=29 and z['stable_pass']>=.5*z['stable'] for z in summary if
               z['method']=='nine' and z['panel'] in ['old','A','B','long'])
    return dict(passed=passed,groups=summary),details,tab

def compute(rows,pairs,first):
    q=read(t.D/'questions.json')
    up,down,hashes=weight_rows(q)
    field=fields()
    with np.load(OLD/'basis.npz') as f:axis=f['axis'][NINE]
    colors=q['design']['colors']
    coef=axis[:,colors.index('brown')]-axis[:,colors.index('white')]
    x=field['input']
    baseline=rounded(x@up.T)
    rel=rms(baseline-field['up'])/rms(field['up'])
    need(rel<.01,'row precision')
    targets=np.unique(pairs)
    y=4.*(a.T[:640,None]==targets)
    need((y.sum(0)==16).all(),'4 per endpoint')
    groups={}
    for method,ix in METHODS.items():
        values=local(field,up,down,coef,ix,y)
        if first:np.savez(D/(method+'.npz'),**values,targets=targets)
        with np.load(D/(method+'.npz')) as f:
            need(np.array_equal(targets,f['targets']) and all(np.array_equal(f[k],v) for k,v in values.items()),'weights')
        groups[method]=values
    ref=np.full((2336,len(targets)),4.)
    groups['uniform']=dict(float_score=ref,bf_score=ref,float_norm=np.zeros_like(ref),bf_norm=np.zeros_like(ref))
    report,rows2,tab=assess(groups,targets,rows,a.original_answers(),pairs)
    report.update(shards=hashes,precision=rel,unchanged=int((baseline==field['up']).sum()),elements=int(baseline.size),
        units=NINE,coefficients=coef.tolist(),uniform='Score-only control. Norm dummy, score already incompatible.')
    host.write(D,report,rows2,tab,first)

def main(args):
    check_write(ROOT,2**30)
    p,rows,pairs=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    need(src.inventory(r.D)==read(r.D/'index.json')['files'],'prior')
    r.verify_data()
    need(min(parent.ram())>8*2**30,'memory')
    if args.action=='local':
        D.mkdir()
        idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
        try:
            compute(rows,pairs,True)
            need(design()[0]==p,'drift')
            idx['state']='completed'
        except BaseException:
            idx.update(error=traceback.format_exc())
            raise
        finally:
            idx.update(end=parent.now(),files=src.inventory(D))
            save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==src.inventory(D),'files')
    if args.action=='verify':compute(rows,pairs,False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
