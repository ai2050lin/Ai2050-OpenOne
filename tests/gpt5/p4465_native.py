"""Post hoc numerical localization. Saved final states and CPU linear algebra only."""
import traceback
from threadpoolctl import threadpool_limits
import p4465_predict as p,p4465_trial as t,p4465_outcome as out,p4465_rank as h
from p4465_predict import (BASE,m,r,a,Path,src,host,parent,file_sha,digest,np,need,read,save,SCALES,validate_plan,check_write,HERE,HUES,f64,rms)
from p4465_audit import bf
from p4462_run import maxima,center
ROOT=BASE/'native'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
REF='3bde514dcae602547827c13f22eb15c84347aaa4b023364a78f80416336c7a00'
RULE=('Exploratory numerical diagnostic after P4465. Retain original outcomes. No fit. GPU replay final head only. '
 'Apply actual final gamma and 48 output rows to saved BF16 pre-norm h40 using CPU FP64. Compare differential '
 'of the unrounded head at clean h40 applied to predicted and actual hidden differences. Separately compare '
 'unrounded normalized, BF16 norm cast and final BF16 rounded. Preserve all states B0-B39 as recorded. '
 'For each original top two token IDs recompute the pairwise gap before rounding, and adjudicate lost '
 'unique firsts due to ties separately, do not claim full FP64 order. Require all 48 score variants and top2 scores and IDs identical using native CUDA head. '
 'Preserve failed FP64 approximation and report its original .999 gate separately, never relax. Hypothesis removing output numerical rounding reduces centred hue change RMSE '
 'by >=25% for both small doses. Show absolute RMS, interaction, no attribution by subtracting variances. '
 'Re-evaluate only recorded comparisons, 2 GiB disk CPU and GPU 600s each, GPU>=8 GiB, RAM>=6GiB.')
def design():
    need(file_sha(BASE/'verification.json')==REF,'prior')
    q=p.c.prior()
    plan=m.base_plan(__file__,[Path(t.__file__),Path(p.__file__),Path(h.__file__),Path(out.__file__),HERE/'p4465_audit.py',
        HERE/'p4462_run.py',HERE/'p4465_head.py',HERE/'p4465_precision.py'],'P4465 仅恢复原生末层数值和全词表并列，保留 CPU 近似失败',
        '分开连续读出预测误差、舍入和真实并列。','末层连续读出误差低于原误差至少四分之一。',
        '冻结参数与原有 hs40 上的精度交叉，仅复算原场。','前层非线性或重复舍入、竞争色切换、低幅值分母。',RULE,
        'p4465-native',2048,q,p.cohort(q),dict(layers=[40],readouts=['answer'],targets=['B34/U9998'],
        boundary='Saved BF16 h40 and parameter slices, CPU arithmetic.'),dict(verification=REF,failed='42b9d4de35e642cd233c21c612f7871bdaa7ebe65dfaf7164297a34edde3147c'))
    plan['acquisition'].update(inputs_sha256=digest([x['ids'] for x in q['cases']]),precision='CUDA BF16 native head batch64, CPU FP64 decomposition')
    validate_plan(plan)
    return plan,q
@threadpool_limits.wrap(limits=2)
def compute(q,first):
    import torch
    from safetensors import safe_open
    torch.set_num_threads(2)
    obs=out.load(t.D/'observed.npz');pred=out.load(p.D/'prediction.npz')
    stored=out.load(t.D/'states.npz')
    ids=sum(q['design']['choices'],[])
    topids=np.unique(np.concatenate([v[:,:2].astype(int).ravel() for v in obs.values()]))
    lut={int(x):i for i,x in enumerate(topids)}
    ind=read(parent.MDL/'model.safetensors.index.json')['weight_map']
    akey,bkey='model.norm.weight','lm_head.weight'
    need(ind[akey]==ind[bkey],'shard')
    fn=ind[akey]
    need(file_sha(parent.MDL/fn)==q['snapshot']['hashes'][fn],'shard identity')
    with safe_open(str(parent.MDL/fn),framework='pt',device='cpu') as f:
        gamma=f.get_tensor(akey).float().numpy().astype(float)
        matrix=f.get_tensor(bkey)
        head=matrix[ids].float().numpy().astype(float)
        lookup=matrix[topids].float().numpy().astype(float)
        del matrix
    def cast(x):return f64(bf(x))
    def normalize(x):return (np.mean(x*x,axis=1,keepdims=True)+1e-6)**-.5
    def hue(x):return center(maxima(x,q)[0])
    x=f64(stored['base40'])
    scale=normalize(x)
    def derivative(v):return ((v-x*np.mean(x*v,axis=1,keepdims=True)*scale**2)*scale*gamma)@head.T
    with np.load(p.D/'sensitivity.npz') as h40:dv=h40['all39'].astype(float)
    tangent=derivative(dv)
    main=np.arange(2048)>=256
    support=h.baseline(q)&main
    native_norm=out.load(D/'native.npz')
    original,_=h.unpack(obs['base'],q)
    cases=q['cases']
    table=[dict(case_id=v['case_id'],eligible=bool(ok)) for v,ok in zip(cases,support,strict=True)]
    stats=[];pieces={};base={}
    for key in ['base']+list(SCALES):
        native=obs[key]
        y=f64(stored[key+'40'])
        inv=normalize(y)
        continuous=y*inv*gamma
        approximate=cast(cast(y*inv)*gamma)
        rounded=f64(native_norm[key])
        exact=continuous@head.T
        norm_round=rounded@head.T
        replay=cast(norm_round)
        actual=native[:,4:].astype(float)
        count=int((replay!=actual).sum())
        fp_count=int((cast(approximate@head.T)!=actual).sum())
        pairs=native[:,:2].astype(int)
        diff=lookup[[lut[i] for i in pairs[:,0]]]-lookup[[lut[i] for i in pairs[:,1]]]
        pairgap=np.einsum('ij,ij->i',continuous,diff)
        pairnorm=np.einsum('ij,ij->i',rounded,diff)
        pieces[key+'_fp64']=exact
        pieces[key+'_norm']=norm_round
        for i,rec in enumerate(table):
            rec[key+'_pre']=float(pairgap[i])
            rec[key+'_norm']=float(pairnorm[i])
            rec[key+'_gap']=float(native[i,2]-native[i,3])
            rec[key+'_tie']=bool(native[i,2]==native[i,3])
        if key=='base':
            base=dict(raw=actual,precise=exact,norm=norm_round,baseline_errors=count)
            continue
        step=SCALES[key]
        default=pred[key+'_full'][:,4:].astype(float)
        need(np.array_equal(bf(default),bf(cast(default))),'scores')
        actual_hue=hue(actual)-hue(base['raw'])
        estimated=hue(default)-hue(base['raw'])
        true_cont=hue(exact)-hue(base['precise'])
        est_cont=hue(base['precise']+step*tangent)-hue(base['precise'])
        ideal=hue(base['precise']+derivative(y-x))-hue(base['precise'])
        norm_effect=hue(norm_round)-hue(base['norm'])
        fullerr=estimated-actual_hue
        deeper=est_cont-true_cont
        num=fullerr-deeper
        need(np.allclose(fullerr,deeper+num),'remainder')
        ratio=lambda v:rms(v[main])
        actualcls=h.unpack(native,q)[0]
        tie=(native[:,2]==native[:,3])&support
        lost=(actualcls!=original)&support
        stats.append(dict(arm=key,FP64_norm_estimate_errors=fp_count,FP64_norm_pass=fp_count/replay.size<=.001,FP64_dot_errors=count,values=int(replay.size),original=ratio(fullerr),
          continuous=ratio(deeper),effect=ratio(actual_hue),continuous_effect=ratio(true_cont),
          actual_hidden_nonlinearity=ratio(ideal-true_cont),
          norm_step=ratio(norm_effect-true_cont),final_step=ratio(actual_hue-norm_effect),
          numeric_remainder=ratio(num),cross_term=float((2*num[main]*deeper[main]).mean()),
          gain=1-ratio(deeper)/ratio(fullerr),lost=int(lost.sum()),ties=int(tie.sum()),
          distinct_before_cast=int((tie&(np.abs(pairnorm)>1e-8)).sum()),
          changed_unique=int((lost&~tie).sum())))
    values=dict(base_dot_errors=base['baseline_errors'],native_replay_exact=True,passed=all(y['gain']>=.25 for y in stats[:2]),
        numerical_summary=stats)
    path=D/'precision.npz'
    if first:np.savez(path,**pieces)
    with np.load(path) as f:need(all(np.allclose(f[k],v,rtol=1e-11,atol=1e-11) for k,v in pieces.items()),'linear')
    return values,table,stats
def main(args):
    check_write(ROOT,2**31)
    plan,q=design()
    if args.action=='check':return host.preflight(plan,ROOT,args.token_file)
    host.reviewed(plan,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    for x in (p,t):
        need(src.inventory(x.D)==read(x.D/'index.json')['files'] and
            read(BASE/'verification.json')['runs'][x.__name__]['index']==file_sha(x.D/'index.json'),'parent')
    if args.action=='local':
        D.mkdir();idx=dict(state='failed',start=parent.now(),run_id=None)
        try:
            from p4465_head import native_head
            import os
            need(file_sha(BASE/'precision/local/index.json')==plan['analysis']['selection']['extra']['failed'],'failed receipt')
            os.environ['AI2050_TEST_WORK_DIR']=str(D)
            with p.GpuLease():native_head(D,q)
            host.write(D,*compute(q,True),first=True)
            need(plan==design()[0],'drift')
            idx['state']='completed'
        except BaseException:
            idx['error']=traceback.format_exc()
            raise
        finally:
            idx.update(end=parent.now(),files=src.inventory(D))
            save(D/'index.json',idx)
    need(read(D/'index.json')['files']==src.inventory(D),'identity')
    host.write(D,*compute(q,False),first=False)
    print('verified',file_sha(D/'index.json'))
if __name__=='__main__':main(src.arguments())
