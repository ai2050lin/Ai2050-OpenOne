"""Frozen QK, source-value and downstream G/U interventions on independent cultivar trials."""
from functools import partial
from pathlib import Path
import os
import shutil
import sys
import time
from unittest.mock import patch
from urllib.parse import urlencode
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import fruit_history_qwen as Q
import fruit_history_path as D
from fruit_history_sources import OUT,read
from fruit_history_match import rows
from real_object_color_material import write_lines,COLORS
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save,runtime_identity
from shared.dist_protocol.test_archive import file_sha,digest,validate_plan
from long_color_binding import progress

ENTRY=ROOT/'tests/gpt5/fruit_history_intervention.py'
DEST=OUT/'native-reserve'
METHOD='cgn-matched-history-qk-vo-gu-rescue.v1'
ARMS=('native','source','source_control','query','query_control','restore')
READS=('native','group_off','group_control','group_restore','source','source_control','query','query_control','restore','G','U','GU','GU_control','bypass','remaining')
RULE=dict(scope='After behavioural discovery and confirmation and the native discovery equality/selection gate. Freeze one head, source region and 8 ranked B39 coordinates before the first reserve forward. Reserve contains new accession pairs, target trials, and two unseen phrasings. First run complete 12-token-capped native generation on all six arms per member/frame, with exact previous behavioural gate. If it fails, leave all reserve edits missing.',
    edges='At final readout: capture attention probabilities for matched and rival record region. Ablate the selected region contribution to this single head without renormalizing unaffected weights: delta=-sum p_j V_j. Separately substitute the final rotated query vector of the opposite accession request with identical table and row order; keep all native K/V, apply H(q_other)-H(q_self). Query swap tests the natural request-conditioned head query including its earlier processing. Compare each physical edit with a signed circular shift of the same head delta in its 128-channel subspace rescaled to the achieved native post-VO residual norm, identical intervention layer/token/source distances. Native restoration explicitly subtracts then replaces original BF16 head channels. Original-model first-token scores for all registered colours and top word retained.',
    mediation='At B39 compare native A-group ablation with equal-length rotated residual delta and exact restore. From upstream source ablation restore only native G, U, or their clean product on those eight units, leaving all unselected nodes at their source-ablated values. Rotate achieved GU recovery in residual space at same position for a matched control. Separately return clean post-attention residual while holding corrupted MLP activation, or restore all non-group activations while leaving group and corrupted residual untouched. These are interventional contrasts. Contributions in raw logit units can interact and must not be normalized as an additive causal percentage.',
    criteria='Same 24 held pairs and both wordings. For source removal, opposite-query swap and direct group ablation separately, target metric is logsumexp(supplied colour token logits)-logsumexp(other row colour logits). For suppression require control-minus-edit >0.25 logit and 99% lower>0 clustered separately by pair and trial on both wordings, with exact native head/group restoration on every case, >=80% of pairs retaining all four target/order questions per wording with both achieved doses >=.01 and ratio 0.90..1.10. To claim the entire route, also require clean head source mass difference >.05 and alternate request reduces this difference on both frames and GU-minus-equal-dose control >.10 logit with the same validity and cluster lower>0. Report G-only, U-only, bypass, residual effects even if a link fails. Effects on colour alternatives and full-vocabulary top word recorded for all. Output code indices and observed histories only; exact biological specimen knowledge is outside this design.')

def versions():
    return D.versions()|{ENTRY.relative_to(ROOT).as_posix():file_sha(ENTRY)}

def freeze(w,screen,token):
    checked_dir(DEST,3*2**30,operation='冻结独立品系的逐边干预')
    result=read(screen/'conclusion.json');beh=read(w/'conclusion.json')
    assert result['passed'] and result['parent']==beh['run'] and beh['gates']['confirm']['passed']
    c=Client(token_file=token);checks=[]
    for field,term in [('method',METHOD),('q','真实品种历史读取'),('q','恢复'),('q','错配')]:
        h=c.request('/runs?'+urlencode({field:term,'limit':24}));checks.append(dict(term=term,n=h['total'],runs=[r['id'] for r in h['items']]))
    assert checks[0]['n']==0
    refs={}
    for src in (w,screen):
        rid=read(src/'conclusion.json')['run'];ack=c.request('/runs/'+rid+'/receipt?verify=true');assert ack['readback_verified'] and not ack['missing_core_roles']
        for n in ('questions.jsonl','case_results.jsonl','conclusion.json'):assert file_sha(src/n)==next(a['sha256'] for a in ack['artifacts'] if a['name']==n)
        refs[rid]=ack['receipt_sha256']
    save(DEST/'history.json',dict(queries=checks,parents=refs,frozen_candidate=result['candidate'],screen_run=result['run']))
    p=read(w/'protocol.json');s=p['analysis']['selection'];qs=[q for q in rows(w/'questions.jsonl') if q['stage']=='reserve'];write_lines(DEST/'questions.jsonl',qs)
    h=file_sha(DEST/'questions.jsonl');v=versions();s=s|dict(rules=RULE,versions=v,candidate=result['candidate'],freeze=file_sha(DEST/'history.json'))
    plan=p|dict(title='独立品系上真实历史选色的 QK、来源写入、B39 G/U 阻断与原生恢复',objective='验证同一来源头和末层单元能否在未见品系、试验和句式上中介选词。',principle=RULE['edges'],criteria=RULE['criteria'],hypothesis='正确身份使头优先读取对应记录，去除来源写入降低该色分差，其部分影响经选定 B39 单元。',alternatives='头的来源可读但写入无决定作用；可经残差旁路或其他末层单元送达。',entrypoint_sha256=file_sha(ENTRY),
        dataset=p['dataset']|dict(id='cgn-reserved-pairs-path-test',case_count=len(qs),content_sha256=h,questions_file_sha256=h,split_manifest_sha256=digest([q['case_id'] for q in qs]),exposure='Untested Qwen prompts; physical reference publicly known and already analyzed retrospectively.'),
        acquisition=p['acquisition']|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=file_sha(ENTRY),questions_file_sha256=h,code_sha256=digest(v),environment_sha256=digest(runtime_identity()),capture=dict(layers=[result['candidate']['block'],39],readouts=['last prompt token','target and alternate record spans'],boundary='Individual head source probabilities, real V/O edits and achieved residual norms, B39 native and corrupted G/U/A, full natural G/U/A/post/y and logits per intervention.')),
        analysis=dict(method_version=METHOD,selection=s,code_sha256=digest(v),scoring_sha256=digest(RULE),required_artifact_roles=['questions','results','case_results','native_field']))
    validate_plan(plan);save(DEST/'plan.json',plan);print('Frozen held path',h,result['candidate'],flush=True)

def run_paths(m,qs,s):
    t=m.t;candidate=s['candidate'];block=candidate['block'];h=candidate['head'];uix=candidate['units'];ridx=D.ROLES.index(candidate['region']);width=s['width']
    assert block<39 or block==39
    chunks=D.batches(m,qs,width);triangle=t.ones(width,width,device='cuda',dtype=t.bool).tril();t0=time.monotonic()
    pairs=t.tensor([1,0,3,2,5,4,7,6],device='cuda')
    for c in chunks:
        for j,q in enumerate(c['rows']):
            partner=c['rows'][j^1]
            assert q['family_id']==partner['family_id'] and q['frame']==partner['frame'] and q['order']==partner['order'] and q['member']!=partner['member']
        c['x']={'native':c['x']};c['saved']={};c['edits']={};c['exact']=t.ones(8,dtype=t.bool,device='cuda')
    def norm(z):return z.float().norm(dim=-1)
    for b in range(40):
        with m.block(b) as l:
            for c in chunks:
                valid=c['valid'];pos=(valid.cumsum(-1)-1).masked_fill(~valid,0);mask=triangle&valid[:,None,None,:]
                inputs=c['x'];next_x={};results={};cache={}
                for arm in (ARMS if b>=block else ('native',)):
                    key='native' if b==block else arm
                    if key not in cache:
                        x=inputs[key].cuda();q,k,v=m.qkv(l,x,m.rope(x,pos));z=m.attention(l,q,k,v,mask).reshape_as(x)
                        if b==block:
                            w=m.read(q[:,:,-1:],k,valid[:,None,None,:])[:,h,:]
                            q2=q[pairs,:,-1:];alt=m.read(q2,k,valid[:,None,None,:])[:,h,:]
                            vv=v[:,h//m.groups].float();region=c['region'][:,ridx].float()
                            c['saved']['prob']=t.stack([(w[:,None]*region).sum(-1),(alt[:,None]*region).sum(-1)],1).cpu()
                            sel=region[:,0];weight=l.self_attn.o_proj.weight[:,h*128:(h+1)*128].float()
                            src=-t.einsum('bt,btd->bd',w*sel,vv);swap=t.einsum('bt,btd->bd',alt-w,vv)
                            deltas={'source':src,'query':swap}
                            for n in ('source','query'):
                                rotate=deltas[n].roll(37,-1).clone();rotate[:,::2]*=-1
                                deltas[n+'_control']=rotate*(norm(deltas[n]@weight.T)/norm(rotate@weight.T).clamp_min(1e-9))[:,None]
                            sl=slice(h*128,(h+1)*128)
                            c['saved']['head_channels']=z[:,-1,sl].contiguous().cpu()
                            c['saved']['source_channels']=(-src).cpu()
                        if b==block:cache[key]=(x,z)
                    else:x,z=cache[key]
                    zz=z
                    if b==block and arm!='native':
                        zz=z.clone();orig=z[:,-1,sl]
                        if arm=='restore':
                            zz[:,-1,sl]=(orig.float()+deltas['source']).to(orig.dtype);zz[:,-1,sl]=orig
                        else:zz[:,-1,sl]=(orig.float()+deltas[arm]).to(orig.dtype)
                    post=x+l.self_attn.o_proj(zz)
                    if b==block:
                        if arm=='native':p0=post[:,-1].float().clone()
                        else:c['edits'][arm]=norm(post[:,-1].float()-p0).cpu().tolist()
                    nh=l.post_attention_layernorm(post);g=l.mlp.gate_proj(nh);u=l.mlp.up_proj(nh);a=l.mlp.act_fn(g)*u;y=post+l.mlp.down_proj(a)
                    if arm=='native':base_y=y
                    if arm=='restore':c['exact'] &= (base_y==y).all(-1).all(-1)
                    if b!=39:next_x[arm]=y.cpu();continue
                    results[arm]=y[:,-1].clone()
                    if arm not in ('native','source'):continue
                    def project(activation):
                        return (post+l.mlp.down_proj(activation))[:,-1]
                    if arm=='native':
                        g0=g[:,-1,uix].clone();u0=u[:,-1,uix].clone();a0=a[:,-1].clone();clean_post=post[:,-1].clone()
                        z0=a.clone();z0[:,-1,uix]=0;off=project(z0);delta=off.float()-y[:,-1].float()
                        results['group_off']=off;results['group_control']=(y[:,-1].float()+Q.B.rotate(delta)).to(y.dtype)
                        z0[:,-1,uix]=a0[:,uix];results['group_restore']=project(z0)
                        c['saved']['clean_gua']=t.stack((g0,u0,a0[:,uix]),-1).cpu()
                        c['edits']['group_off']=norm(delta).cpu().tolist();c['edits']['group_control']=norm(results['group_control']-y[:,-1].float()).cpu().tolist()
                    else:
                        c['saved']['blocked_gua']=t.stack((g[:,-1,uix],u[:,-1,uix],a[:,-1,uix]),-1).cpu()
                        for n,replace in [('G',l.mlp.act_fn(g0)*u[:,-1,uix]),('U',l.mlp.act_fn(g[:,-1,uix])*u0),('GU',a0[:,uix])]:
                            z0=a.clone();z0[:,-1,uix]=replace;results[n]=project(z0)
                        d=results['GU'].float()-y[:,-1].float();results['GU_control']=(y[:,-1].float()+Q.B.rotate(d)).to(y.dtype)
                        c['edits']['GU']=norm(d).cpu().tolist();c['edits']['GU_control']=norm(results['GU_control'].float()-y[:,-1].float()).cpu().tolist()
                        results['bypass']=clean_post+l.mlp.down_proj(a)[:,-1];z0=a.clone();z0[:,-1]=a0;z0[:,-1,uix]=a[:,-1,uix];results['remaining']=project(z0)
                c['x']=next_x
                if b==39:
                    c['exact'] &= (results['group_restore']==results['native']).all(-1)
                    c['scores']={};c['tops']={}
                    for n in READS:
                        logits=m.logits(results[n]);c['scores'][n]=Q.B.logits_info(logits,s['choices']).cpu().tolist();c['tops'][n]=logits.argmax(-1).tolist()
        if not b or (b+1)%4==0:progress('Reserved original model, QK / VO / G / U / bypass',b+1,40,t0,m)
    rows_out=[];values={}
    for c in chunks:
        for j,q in enumerate(c['rows']):
            margins={n:sc[j][COLORS.index(q['own'])]-sc[j][COLORS.index(q['other'])] for n,sc in c['scores'].items()}
            rows_out.append(dict(case_id=q['case_id'],equal=bool(c['exact'][j]),margins=margins,doses={n:v[j] for n,v in c['edits'].items()},mass=c['saved']['prob'][j].tolist(),scores={n:v[j] for n,v in c['scores'].items()},tops={n:v[j] for n,v in c['tops'].items()}))
        for n,arr in c['saved'].items():values.setdefault(n,[]).append(arr.float().numpy())
    return rows_out,{n:np.concatenate(a) for n,a in values.items()}

def evaluate(edits,questions):
    desc={};rng=np.random.default_rng(314503)
    for frame in range(2):
        rr=[(r,questions[r['case_id']]) for r in edits if questions[r['case_id']]['frame']==frame];panels={}
        for n,ctrl,sign,threshold in [('source','source_control',-1,.25),('query','query_control',-1,.25),('group_off','group_control',-1,.25),('GU','GU_control',1,.10)]:
            grouped={}
            for r,q in rr:
                ds=r['doses'];ok=r['equal'] and min(ds[n],ds[ctrl])>=.01 and .9<=ds[ctrl]/max(ds[n],1e-12)<=1.1
                grouped.setdefault((q['family_id'],q['trial']),[]).append((ok,sign*(r['margins'][n]-r['margins'][ctrl])))
            pair=[(i,t,np.mean([d for _,d in v])) for (i,t),v in grouped.items() if len(v)==4 and all(ok for ok,_ in v)]
            ci=[]
            for idx in (0,1):
                groups={}
                for row in pair:groups.setdefault(row[idx],[]).append(row[2])
                if not groups:ci.append(None);continue
                vals=np.array([[sum(a),len(a)] for a in groups.values()]);draws=rng.integers(len(vals),size=(16000,len(vals)));sums=vals[draws].sum(1)
                ci.append(np.quantile(sums[:,0]/sums[:,1],[.005,.995]).tolist())
            effect=float(np.mean([z for _,_,z in pair])) if pair else None
            panels[n]=dict(matched=len(pair),pairs=len(grouped),mean=effect,ci99=ci,passed=bool(len(pair)>=.8*len(grouped) and effect is not None and effect>threshold and all(a and a[0]>0 for a in ci) and all(r['equal'] for r,_ in rr)))
        m=np.array([r['mass'] for r,_ in rr]);d=(m[:,:,0]-m[:,:,1]).mean(0);br={n:float(np.mean([r['margins'][n]-r['margins']['source'] for r,_ in rr])) for n in ('G','U','GU','bypass','remaining','native')}
        desc[str(frame)]=dict(panels=panels,normal_selectivity=float(d[0]),alternate_selectivity=float(d[1]),branches=br,passed=bool(all(p['passed'] for p in panels.values()) and d[0]>.05 and d[1]<d[0]))
    return dict(frames=desc,passed=all(v['passed'] for v in desc.values()))

def collect():
    import torch
    from kv_bf_q14 import Engine
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);p=read(qp.parent/'protocol.json');s=p['analysis']['selection'];qs=rows(qp);qmap={q['case_id']:q for q in qs}
    assert s['versions']==versions() and s['freeze']==file_sha(DEST/'history.json') and file_sha(qp)==p['dataset']['content_sha256'] and digest(p)==read(qp.parent/'preflight.json')['plan_sha256']
    w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),3*2**30,operation='新真实品系的路径干预');Q.P.checked_model_snapshot()
    rid=read(qp.parent/'review.json')['server_run_id'];report=dict(run=rid,state='running',candidate=s['candidate']);records=[];arts={'sources.zip':'reproducibility'}
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for n in versions():z.write(ROOT/n,n)
        z.write(DEST/'history.json','candidate-freeze.json')
    def flush():
        write_lines(w/'case_results.jsonl',records);save(w/'conclusion.json',report)
        save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in arts.items()]))
    flush()
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode(),patch.object(Q.S,'WIDTH',s['width']),patch.object(Q.S,'BATCH',8):
        m=Engine()
        try:
            for i in range(0,len(qs),144):
                chunk=[q|dict(cohort='reserve-'+str(i//144)) for q in qs[i:i+144]]
                native,rr,n=Q.S.strict_generate(m,chunk,s,w);del native;arts[n]='native_field'
                for r in rr:
                    q=qmap[r['case_id']]
                    for k in ('id','stage','trial','arm','order','member','supplied','actual','own','other','crop_prior','first_row','last_row'):r[k]=q[k]
                    r['correct']=bool(r['eos'] and r['output']==r['actual'])
                records.extend(rr);flush()
            report['behavior']=Q.gate(records);flush()
            if report['behavior']['passed']:
                linked=[q for q in qs if q['arm']=='linked'];by={r['case_id']:r for r in records};all_edits=[]
                for i in range(0,len(linked),48):
                    group=linked[i:i+48];edits,values=run_paths(m,group,s)
                    n=f'path-{i//48}.npz';np.savez_compressed(w/n,ids=[q['case_id'] for q in group],**values);arts[n]='native_field'
                    for r in edits:
                        o=by[r['case_id']];r['equal']=r['equal'] and r['tops']['native']==o['first_token_id'] and r['scores']['native']==o['color_scores'];o['intervention']=r
                    all_edits.extend(edits);flush()
                report['path']=evaluate(all_edits,qmap)
        finally:m.close()
    for r in records:
        if 'intervention' not in r:r['missing_intervention']='此条件只作行为对照。' if report['behavior']['passed'] else '独立行为门未过。'
    Q.replay(w,records,qs,s['candidate']['units']);arts['object-source-3d.html']='derived'
    report.update(state='completed',prepared=len(qs),measured=len(records),intervened=sum('intervention' in r for r in records));flush()

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4])
    else:collect()
