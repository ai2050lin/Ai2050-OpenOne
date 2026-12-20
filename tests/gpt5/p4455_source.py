"""P4455: local decomposition of the native up branch on the exposed P4454 panel."""
import argparse,csv,io,json,time,traceback
import p4454_contract as c
import p4454_run as prev
from p4454_contract import (Path,BASE,read,save,need,freeze,file_sha,check_write,digest,
                            parent,cap,np,validate_plan,Client,runtime_identity)
OUT=BASE/'p4455'/'revised'
PLAN=OUT/'plan.json'
PF=OUT/'preflight.json'
D=OUT/'local'
ID='d527a762e6cd7b6ab9baa4f5a4224dc060dce717f7330162b9bf4b3f9de3f97a'
KS=[1,8,32,128,512,1024,5120]
RULE=('Same local P4454 acquisition, all 416 cases, no model replay. Hash native fields and touched weights. '
      'B34 up row 9998, direct dot from recorded input in FP64. Require abs error <=0.0001+0.005*abs(dot), '
      'report BF16 bit agreement, product exact, post-RMS relative L2 <=0.01, remainder retained. '
      'Decompose each last position into embedding and 34 block increments, post-minus-before B34, '
      'normalization and dot remainders at one pooled reciprocal RMS (all f0 named); include per-row scale term. '
      'Within each template/wording/order subtract mean across objects for skin-minus-inner and report covariance '
      'shares over all f0; f1 secondary. No percentages of storage. Native coordinates ranked on f0 named input '
      'by absolute covariance of weight times normalized feature with up, both centered within role and condition. '
      'Across folds never train on held genus. Compare nested sizes 1,8,32,128,512,1024,5120 vs largest weights, '
      'same role+frame mean, same plus name token length, with matched frame and role intercepts. Score true raw '
      'additive terms, no fitted scaling. Report RMSE and within-pair RMSE; compact candidate requires raw 128 '
      'beat role and weight baselines by >=25% and halve role RMSE for skin-minus-flesh. '
      'Fixed discovery export of rank and means for independent interventions regardless of this result. '
      'Full apple example and counterexamples, no blind, storage, causal, editing or population inference. '
      'CPU only; 256MiB disk, RAM >=3 GiB. No registration or uploads per user.')

def design():
    need(file_sha(c.DEST/'index.json')==ID and file_sha(c.PLAN)=='f2966d236439e16f24c03d51cdd8292fc2df679e38a5fc0cd30d205da55649d7','parent')
    src=read(c.PLAN)
    scripts={p.name:file_sha(p) for p in [Path(__file__).resolve(),*c.CODE]}
    p={k:src[k] for k in ('schema','kind','domains','family_ids','acquisition','dataset')}
    p.update(title='P4455 B34 第 9998 号上投影的逐坐标与输入来源复算',objective='区分物体部位信号、模板、上游写入和尺度。',
             principle='固定原生权重和输入，逐项相加，按属交叉检查小坐标集能否保留分差。',
             hypothesis='128 个按属外选择的原生坐标能以原生幅度解释半数以上的部位差均方根误差。',
             alternatives='共用模板与词长、分散的弱贡献、归一化或其他层已携带信号。',
             criteria=RULE,analysis=dict(method_version='p4455-native-up-ledger-v1',code_sha256=digest(scripts),
               scoring_sha256=digest(RULE),selection=dict(scripts=scripts,parent=ID,runtime=digest(runtime_identity()),
                  panel='f0 role within condition, f1 secondary',k=KS),required_artifact_roles=['case_results','native_field']))
    need(validate_plan(p)[0]==validate_plan(src)[0],'acquisition changed')
    return p

def checked(receipt):
    p=design()
    pf=read(PF)
    need(p==read(PLAN) and digest(p)==pf['plan_sha256'] and pf['preflight_id']==receipt and
         validate_plan(p)==(pf['acquisition_key'],pf['analysis_key']),'preflight')
    need(not any('same_analysis_key' in m['reasons'] and m['state'] in ('running','completed') for m in pf['matches']),'duplicate')
    q=c.reviewed(read(c.PF)['preflight_id'])
    need(read(c.DEST/'index.json')['files']==prev.inventory() and q==read(c.DEST/'questions.json'),'parent data')
    return q

def weights(q):
    import torch
    from safetensors import safe_open
    md=parent.MDL
    filemap=read(md/'model.safetensors.index.json')['weight_map']
    values=[]
    shards={}
    for suffix in ['mlp.up_proj.weight','post_attention_layernorm.weight']:
        name='model.layers.34.'+suffix
        shard=filemap[name]
        path=md/shard
        if shard not in shards:
            shards[shard]=file_sha(path)
            need(shards[shard]==q['snapshot']['hashes'][shard],'weight hash')
        with safe_open(str(path),framework='pt',device='cpu') as f:
            v=f.get_slice(name)[9998:9999].reshape(-1) if 'up_proj' in name else f.get_tensor(name)
            need(v.dtype==torch.bfloat16 and v.shape==(5120,),'native row')
            values.append(v.double().numpy().copy())
    return *values,shards

def raw(d=c.DEST):
    with np.load(d/'natural_b34.npz',allow_pickle=False) as f:
        return tuple(cap.as_float(f[k][0] if k in ('input','post') else f[k][0,:,9998]).astype(float)
                     for k in ('input','post','up','gate','product'))

def ledger(x,h,u,w,gamma):
    inv=1/np.sqrt(np.mean(h*h,axis=-1)+1e-6)
    unrounded=h*inv[:,None]*gamma
    rel=np.linalg.norm(unrounded-x,axis=1)/np.linalg.norm(x,axis=1)
    dot=x@w
    diff=u-dot
    need(np.isfinite(x).all() and np.max(rel)<.01 and np.all(abs(diff)<=.0001+.005*abs(dot)),'rounding or wrong weights')
    return inv,dict(rows=len(h),max_norm_relative=float(max(rel)),max_dot_error=float(max(abs(diff))),
        round_matches=int(np.sum(cap.to_bits(dot)==cap.to_bits(u)))),dot

def project(q,wg):
    old={t['name']:t['sha256'] for t in read(parent.SRC/'local-fields.json')['files']}
    out=[]
    for start in range(0,40,8):
        block=[]
        for folder,prefix in [(parent.SRC,'pilot'),(parent.SRC,'panel'),(c.DEST,'cross')]:
            path=folder/f'{prefix}_states_{start:02d}.npz'
            if prefix!='cross':need(file_sha(path)==old[path.name],'archived state')
            with np.load(path,allow_pickle=False) as f:
                block.append(f['states'][:min(8,35-start),:,-1].copy())
        L=np.concatenate(block,axis=1)
        if start==32:
            with np.load(c.DEST/'before_b34.npz',allow_pickle=False) as f:
                need(np.array_equal(L[2],f['hidden'][:,-1]),'history boundary')
        out.append(cap.as_float(L).astype(float)@wg)
    return np.concatenate(out,axis=0).T

def key(r):
    return (r['form'],r.get('role_form',r['form']),r['order'],r['role'])

def matrix(rows,f):
    idx={(r['item'],*key(r)):i for i,r in enumerate(rows)}
    return np.array([[[idx[o,f,t,order,j] for j in range(2)] for t in range(2) for order in ('NP','PN')] for o in range(20)])

def order_score(a,b):
    return np.argsort(-abs((a*b[...,None]).sum(axis=(0,1,2))),kind='stable')

def rank(contrib,target):
    return order_score(contrib-contrib.mean(0),target-target.mean(0))

def rms(y):return float(np.sqrt(np.mean(y*y)))

def fold(rows,ids,C,u,w):
    y=u[ids]
    lengths=np.array([len(rows[t]['spans']['N']) for t in ids[:,0,0]])
    group=np.array([rows[t]['genus'] for t in ids[:,0,0]])
    A=C[ids]
    order=np.argsort(-abs(w),kind='stable')
    preds={k:np.zeros_like(y) for k in ['role','length',*[f'{mode}{n}' for mode in ('cov','weight') for n in KS]]}
    for family in sorted(set(group)):
        mask=group==family
        train=A[~mask]
        fit=y[~mask]
        center=train.mean(0)
        avg=fit.mean(0)
        preds['role'][mask]=avg
        for j in np.where(mask)[0]:
            m=(~mask)&(lengths==lengths[j])
            preds['length'][j]=y[m].mean(0) if m.any() else avg
        for mode,ix in [('cov',rank(train,fit)),('weight',order)]:
            cum=np.cumsum((A[mask]-center)[...,ix],axis=-1)
            for n in KS:preds[f'{mode}{n}'][mask]=avg+cum[...,n-1]
    scores={}
    for k,v in preds.items():
        diff=v-y
        scores[k]=dict(rmse=rms(diff),pair=rms(diff[:,:,0]-diff[:,:,1]),sign=int(np.sum(np.sign(v)==np.sign(y))),n=y.size)
    s=scores['cov128']
    passed=s['rmse']<=.75*min(scores[k]['rmse'] for k in ('weight128','role')) and s['pair']<=.5*scores['role']['pair']
    return dict(scores=scores,passed=passed),preds

def contrasts(a):
    x=a[:,:,0]-a[:,:,1]
    return x-x.mean(0)

def share(p,y):
    return (p*y[...,None]).sum(axis=(0,1))/np.sum(y*y)

def compute(q):
    rows=q['cases']
    w,gamma,shards=weights(q)
    x,h,u,g,z=raw()
    inv,measures,dot=ledger(x,h,u,w,gamma)
    need(len(x)==416 and np.array_equal(cap.to_bits(g*u),cap.to_bits(z)),'recorded product')
    pre=project(q,gamma*w)
    i0=matrix(rows,0)
    avg=float(inv[i0].mean())
    C=x*w
    last=h@(gamma*w)
    parts=np.column_stack([pre[:,0]*avg,np.diff(pre,axis=1)*avg,(last-pre[:,-1])*avg,
                           last*(inv-avg),dot-last*inv,u-dot])
    names=['embedding',*[f'B{j}' for j in range(34)],'B34_post_minus_input','scale','norm_round','dot_round']
    need(np.max(abs(parts.sum(1)-u))<1e-9 and parts.shape==(416,len(names)),'ledger closure')
    report=dict(measures=measures,scope=RULE,avg=avg,weights=shards,conditions={})
    tables=[]
    fitted={}
    arrays=dict(w=w,gamma=gamma,contributions=C,ledger=parts,up=u,g=g,z=z,inv=inv)
    for f in [0,1]:
        ids=matrix(rows,f)
        results,preds=fold(rows,ids,C,u,w)
        a=C[ids]
        y=u[ids]
        ix=rank(a,y)
        arrays['rank'+str(f)]=ix
        arrays['means'+str(f)]=a.mean(0)
        for k,v in preds.items():arrays[f'cv{f}_'+k]=v
        arrays[f'indices{f}']=ids
        target=contrasts(y)
        share_parts=share(contrasts(parts[ids]),target)
        need(abs(share_parts.sum()-1)<1e-10,'conservation')
        unit=share(contrasts(a),target)
        spread=a-a.mean(0)
        yc=y-y.mean(0)
        covariance=(spread*yc[...,None]).sum((0,1,2))/np.sum(yc*yc)
        for j in range(len(ix)):
            i=int(ix[j])
            tables.append(dict(frame=f,rank=j+1,coordinate=i,up_weight=w[i],gamma=gamma[i],
                centered_share=covariance[i],paired_share=unit[i],rms=rms(spread[...,i]),
                apple_skin=a[8,0,0,i],apple_flesh=a[8,0,1,i],apple_diff=a[8,0,0,i]-a[8,0,1,i]))
        results.update(paired_share=dict(zip(names,share_parts.tolist())),top=ix[:32].tolist(),
            centered_cumulative={str(n):float(covariance[ix[:n]].sum()) for n in KS},
            paired_cumulative={str(n):float(unit[ix[:n]].sum()) for n in KS},
            pair_rms=rms(target),sign_detail='sign includes zeros')
        report['conditions'][str(f)]=results
        for step,i in np.ndenumerate(ids):
            fitted[i]={k:float(v[step]) for k,v in preds.items()}
    cases=[]
    for i,r in enumerate(rows):
        cases.append(dict(case_id=r['case_id'],item=r['item'],noun=r['noun'],frame=r['form'],phrase=r['phrase'],
           order=r['order'],role=r['role'],up=u[i],gate=g[i],product=z[i],dot=dot[i],before_b34=pre[i,-1]*avg,
           **dict(zip(names,parts[i].tolist())),**{'predict_'+k:v for k,v in fitted.get(i,{}).items()}))
    return report,cases,tables,arrays

def write_csv(path,items):
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=list(items[0]))
    w.writeheader()
    w.writerows(items)
    b=s.getvalue().encode('utf-8-sig')
    if not path.exists():
        with path.open('xb') as f:f.write(b)
    need(path.read_bytes()==b,'table drift '+path.name)

def inventory(folder):
    return {p.name:file_sha(p) for p in sorted(folder.iterdir()) if p.name!='index.json'}

def run(args):
    check_write(OUT,256*2**20)
    if args.action=='check':
        OUT.mkdir(exist_ok=True)
        need(not PF.exists(),'existing check')
        p=design()
        freeze(PLAN,p)
        pf=Client(token_file=args.token_file).preflight(p)
        save(PF,pf)
        print(pf['preflight_id'],pf['plan_sha256'],len(pf['matches']),len(pf['historical_matches']))
        for m in pf['matches']:
            if set(m['reasons'])&{'same_acquisition_key','same_analysis_key'}:print(m['run_id'],m['title'],m['reasons'])
        return
    q=checked(args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    need(min(parent.ram())>3*2**30,'memory')
    if args.action=='local':
        D.mkdir()
        idx=dict(start=parent.now(),state='failed',run_id=None,scope=RULE)
        try:
            report,cases,tables,data=compute(q)
            save(D/'conclusion.json',report)
            write_csv(D/'cases.csv',cases)
            write_csv(D/'coordinates.csv',tables)
            np.savez(D/'native.npz',**data)
            with (D/'case_results.jsonl').open('x',encoding='utf8') as f:
                for case in cases:print(json.dumps(case,ensure_ascii=False),file=f)
            need(design()==read(PLAN),'plan drift')
            idx['state']='completed'
        except BaseException:
            idx['error']=traceback.format_exc()
            raise
        finally:
            idx.update(end=parent.now(),files=inventory(D))
            save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==inventory(D),'inventory')
    report,cases,tables,data=compute(q)
    need(read(D/'conclusion.json')==report and [json.loads(s) for s in (D/'case_results.jsonl').read_text(encoding='utf8').splitlines()]==cases,'readback')
    write_csv(D/'cases.csv',cases)
    write_csv(D/'coordinates.csv',tables)
    with np.load(D/'native.npz',allow_pickle=False) as saved:
        need(set(saved.files)==set(data) and all(np.array_equal(saved[k],v) for k,v in data.items()),'arrays')
    print('verified',file_sha(D/'index.json'),report['measures'])

def arguments():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['check','local','verify'])
    ap.add_argument('--token-file',type=Path)
    ap.add_argument('--preflight-id')
    return ap.parse_args()

if __name__=='__main__':run(arguments())
