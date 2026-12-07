"""Trace fixed U6198 at three native positions and test reconstruction of the local B36 MLP input."""
from collections import Counter,defaultdict
from pathlib import Path
from urllib.parse import urlencode
import json
import shutil
import sys
from time import monotonic

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer
import u6198_wording_controls as prior
from u6198_wording_controls import ROOT,HERE,WHITE,FIRST,U,ARMS,MDL,CENTER,TOKEN_FILE,Client,Center,assert_closed,checked_dir,read,save,file_sha,digest,readback,validate_plan,write_questions,lines,snapshot
from c022_bounded_bf16_reader import bf16_range

OUT=ROOT/'u6198_source_positions_v1'
GREEN=ROOT/'green_source_shape_behavior_v1'
GREEN_CAP=ROOT/'green_photo_discovery_capacity_v1'
SHAPES=ROOT/'white_source_competition_capacity_v1'
ONSET=ROOT/'white_same_word_source_onset_v1'
TRANSFER=ROOT/'white_source_protocol_transfer_v1'
SCRIPT=Path(__file__).resolve()
VIEW=SCRIPT.with_suffix('.html')
METHOD='u6198-source-positions.v1'
RUN='u6198-source-positions-v1'
SITES=('noun_end','attribute','answer_prefix')
CONTRASTS={'source':('recall','copy'),'reported_colour':('copy','foil'),'attribute_request':('recall','shape')}
RULE=dict(
    question='Across which observed token intervals does B36/U6198 separate the two white answers? How much of its difference is already readable by its own fixed gate/up weights from the incoming block residual, and how much appears during B36?',
    roster='Retain all 34 already-open families of the last analysis, its exact 12 calibration / 22 evaluation split and the pre-existing per-family stable-outputs flags, including all excluded cases. Primary description is the same 11 eligible evaluation families; no new prospective claim. Read original text/IDs, token identity at each site, three locations and actual complete outputs. Contrast recall-copy (same white first ID), copy-foil (change stated colour only), recall-shape (same pending entry/instruction; different property and result). Enumerate native knowledge/recorded instructions crossed with pending/white/gray record on otherwise identical colour prompt. Do not impute any missing cells. Green material and alternate protocol are capacity audits, not white samples or nonwhite activation.',
    identity='For both frames and all arms require identical same-family original input IDs through the noun for the prefix control. For each exact identical measured prefix verify bitwise equality at the native sites in G/U/A of candidate and nine frozen matched controls. Check candidate answer values exactly against the prior archive for every row. If prefix matching fails, retain rows and suppress that family for onset scoring. Attribute and final source contrasts require matching token ID and position between recall and copy; report unaligned or mismatched without substitution. First difference means earliest of THREE measured positions, never exact first token of the full sequence.',
    measures='For each comparison/position/wording retain signed differences in G/U/A, unthresholded. For recall-minus-copy report earliest genuine nonzero A and earliest abs(delta A)>=1 (one native activation unit, descriptive), plus same-sign and reversal counts between frames at attribute/answer with zero separate. Compute source x wording as (recall1-copy1)-(recall0-copy0). Split signed A contrast symmetrically into dSiLU(G)*mean(U) plus dU*mean(SiLU(G)) and native BF16 product discrepancy. Also compare within-family sign of attribute versus answer with abstentions at zero. Reuse each control unchanged, keep all-family counts, not another search for high-responding units.',
    block='Read hs36,hs37, all native B36 products at the three original sites; gamma and original Wgate/Wup/Wdown from the same snapshot. CPU no-attention diagnostic uses hs36 passed through the B36 post-attention RMSNorm and gate/up projection (BF16 norm, weights, product and rounding). Native minus this diagnostic includes attention and normalization interactions. A second, independent estimate of the actual post-attention residual subtracts rounded Wdown*A from hs37 then rounds to BF16. Subtraction cannot invert rounding uniquely. Reproject estimated vectors into G/U and compare against actual archived scalars for U6198, all nine controls and 32 deterministic additional B36 units (seed 3742). For each tensor and group require median absolute error <=0.0625 and p95 <=0.25 and maximum <=1, plus candidate native product reconstruction within one BF16 ulp for every case/site. Report failure and residuals; no substitution for native values. Down projection computed in CPU FP32 and rounded BF16; different kernel reduction order may contribute error. No fetch of unobserved keys/values, no new head intervention.',
    scope='Retrospective measurements only. Show candidate source effect already present at block input vs change during the block, in native activation units. Opposite signs and near-zero readouts remain explicit; quotient-based explained percentages not used. Keep Phase 3741 16 family/16 matched-unit gate and original 64-family/24-shape behaviour and independent-prediction prerequisites for interventions. Reuse server-verified archives, 0 GPU seconds. Independent external shape truth separate from repeated wording.')


def sources():
    shards=sorted({v['artifact'] for v in read(WHITE/'case_results.json') if 'artifact' in v})
    return [(prior.OUT,['case_results.jsonl','white-unit-controls.npz','questions.jsonl','protocol.json','conclusion.json','roster.json']),
            (WHITE,['questions.jsonl','case_results.json','protocol.json']+shards),(FIRST,['native-00.npz','protocol.json']),
            (GREEN,['questions.jsonl','case_results.json','conclusion.json','protocol.json']),
            (GREEN_CAP,['conclusion.json','protocol.json']),(SHAPES,['case_results.json','conclusion.json','protocol.json']),
            (ONSET,['questions.jsonl','conclusion.json','protocol.json']),(TRANSFER,['questions.jsonl','conclusion.json','protocol.json'])]


def search():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    proof={}
    for k,t in [('method',METHOD),('q','U6198'),('q','同物同白词'),('q','属性词状态'),('q','恢复注意力'),('q','同词 green')]:
        q=cli.request('/runs?'+urlencode({k:t,'limit':100}));proof[t]=dict(total=q['total'],hits=[[r['id'],r['plan']['title']] for r in q['items']])
    lineage={}
    for dr,names in sources():
        r=read(dr/'server-receipt.json')
        try:
            current=cli.request('/runs/'+r['run_id']+'/receipt?verify=true')
            assert current['readback_verified'] and current['receipt_sha256']==r['receipt_sha256'];state='current_verified'
        except RuntimeError as e:
            if 'archive HTTP 404 at ' not in str(e):raise
            current=r;state='historical_receipt_current_404'
        hs={a['name']:a['sha256'] for a in current['artifacts']}
        for i,n in enumerate(names):
            assert file_sha(dr/n)==hs[n]
            if i%8==0:print('Checked',dr.name,i+1,'/',len(names),flush=True)
        lineage[dr.name]=dict(run=r['run_id'],state=state,receipt=r['receipt_sha256'],files={n:hs[n] for n in names})
    if not (OUT/'centre-search.json').exists():save(OUT/'centre-search.json',proof|dict(sources=lineage))
    print({k:v['state'] for k,v in lineage.items()},flush=True)


def register():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    proof=read(OUT/'centre-search.json');plan=read(WHITE/'protocol.json')
    assert all(proof['sources'][d.name]['state']=='current_verified' for d in (prior.OUT,WHITE,FIRST))
    assert snapshot(MDL)==plan['acquisition']['model_snapshot'] and file_sha(MDL/'tokenizer.json')==plan['acquisition']['tokenizer_sha256']
    ctrl=read(prior.OUT/'conclusion.json')['white']['controls']
    split=read(prior.OUT/'roster.json')
    rng=np.random.default_rng(3742);extra=[int(i) for i in rng.permutation(17408) if i not in [U]+ctrl][:32]
    panel=[r for r in lines(prior.OUT/'case_results.jsonl') if r['kind']=='white']
    assert len(ctrl)==9 and len(panel)==34
    spec=dict(rules=RULE,parents=proof['sources'],calibration=split['calibration'],evaluation=split['evaluation'],
        eligible={r['case_id']:r['eligible'] for r in panel},units=[U]+ctrl+extra,source_controls=ctrl,code={p.name:file_sha(p) for p in (SCRIPT,VIEW)},
        positions=SITES,contrasts=CONTRASTS,gpu_seconds=0)
    plan.update(title='B36/U6198 白色同词来源差异的三个位置与块内门值复算',objective=RULE['question'],principle=RULE['block'],
        hypothesis='The source contrast is already detectable with the same native B36 read weights at the attribute token and has a consistent direction across phrasings.',
        alternatives='The record word, the instruction, lexical priors and answer-position preparation all change the contrast; numerical recovery of a post-attention vector has finite precision.',
        criteria=RULE['identity']+' '+RULE['scope'],analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(RULE),code_sha256=digest(spec['code']),
                 required_artifact_roles=['case_results','questions','results','protocol','script','log','native_field','reproducibility']))
    validate_plan(plan)
    if not (OUT/'registration.json').exists():
        assert proof[METHOD]['total']==0 and cli.request('/runs?method='+METHOD+'&limit=1')['total']==0
        pre=cli.preflight(plan);rid=proof['sources'][WHITE.name]['run']
        assert any(m['run_id']==rid and 'same_acquisition_key' in m['reasons'] for m in pre['matches'])
        save(OUT/'preflight.json',pre);save(OUT/'protocol.json',plan)
        reg=cli.start(pre,RUN,'analysis_only','固定 U6198 和既有匹配单元，对齐三个测点，重算进块残差读出并检验块内近似恢复。',rid)
        assert reg['plan_sha']==digest(plan);save(OUT/'registration.json',reg)
    assert digest(plan)==digest(read(OUT/'protocol.json'))


def decode(bits):
    return (bits.astype(np.uint32)<<16).view(np.float32)


def bf(x):
    u=np.asarray(x,dtype=np.float32).view(np.uint32)
    return ((u+0x7fff+((u>>16)&1))&np.uint32(0xffff0000)).view(np.float32)


def weights(name,rows=None):
    idx=read(MDL/'model.safetensors.index.json')['weight_map']
    p=MDL/idx[name];shape,off=bf16_range(p,name)
    bits=np.memmap(p,dtype='<u2',mode='r',offset=off,shape=shape)
    return decode(bits if rows is None else bits[rows])


def product(g,u):
    return bf(bf(g*expit(g))*u)


def get_fields(spec,qs):
    ids=sorted(qs);lookup={k:i for i,k in enumerate(ids)};us=spec['units'];target=set(ids)
    grouped=defaultdict(list)
    for r in read(WHITE/'case_results.json'):
        if r['case_id'] not in target:continue
        file=WHITE/r['artifact'] if 'artifact' in r else FIRST/r['parent_native_values']['name']
        grouped[file].append(r)
    gpu_shape=(len(ids),3,len(us),3)
    actual=np.empty(gpu_shape,np.float32);pre=np.empty_like(actual);recovered=np.empty_like(actual)
    post_bits=np.empty((len(ids),3,5120),dtype=np.uint16)
    stem='model.layers.36.';wg=weights(stem+'mlp.gate_proj.weight',us);wu=weights(stem+'mlp.up_proj.weight',us)
    gamma=weights(stem+'post_attention_layernorm.weight');down=weights(stem+'mlp.down_proj.weight')
    eps=read(MDL/'config.json')['rms_norm_eps'];start=monotonic();seen=set()
    def project(x):
        normalized=bf(bf(x/np.sqrt((x*x).mean(-1,keepdims=True)+eps))*gamma)
        gs=bf(normalized@wg.T);vs=bf(normalized@wu.T)
        return np.stack([gs,vs,product(gs,vs)],-1)
    for f,rows in sorted(grouped.items()):
        with np.load(f,allow_pickle=False) as z:
            cids=z['ids'].tolist();take=[r['artifact_row'] for r in rows]
            dest=[lookup[r['case_id']] for r in rows]
            assert all(cids[i]==r['case_id'] for i,r in zip(take,rows)) and not seen.intersection(dest)
            seen.update(dest)
            for j,key in enumerate(['g','u','a']):
                sub=z[key][take,36]
                assert sub.shape==(len(dest),3,17408) and sub.dtype==np.uint16
                actual[dest,:,:,j]=decode(sub[:,:,us])
                if key=='a':all_a=decode(sub)
            hs=z['residual'][take,36:38];h0,h1=decode(hs[:,0]),decode(hs[:,1])
            y=bf(all_a.reshape(-1,17408)@down.T).reshape(h0.shape)
            post=bf(h1-y)
            post_bits[dest]=(post.view(np.uint32)>>16).astype(np.uint16)
            pre[dest]=project(h0);recovered[dest]=project(post)
        t=monotonic()-start
        print(f'Checked B36 rows {len(seen)}/{len(ids)}, elapsed {t:.1f}s ETA {t*(len(ids)-len(seen))/len(seen):.1f}s',flush=True)
    assert seen==set(range(len(ids))) and all(np.isfinite(x).all() for x in [actual,pre,recovered])
    native_a=actual[:,:,:,2];est=product(actual[:,:,:,0],actual[:,:,:,1])
    def order(x):
        raw=(x.view(np.uint32)>>16).astype(np.int32)
        return np.where(raw>=32768,-(raw-32768),raw)
    candidate_ulp=np.abs(order(est[:,:,0])-order(native_a[:,:,0]))
    qa=dict(candidate_product_identical=int((candidate_ulp==0).sum()),candidate_product_n=candidate_ulp.size,
            candidate_product_max_ulp=int(candidate_ulp.max()),local={})
    for label,slots in [('candidate',slice(0,1)),('matched',slice(1,10)),('independent_units',slice(10,None))]:
        qa['local'][label]={}
        for j,k in enumerate(['G','U']):
            err=np.abs(recovered[:,:,slots,j]-actual[:,:,slots,j])
            m,p95,mx=map(float,[np.median(err),np.quantile(err,.95),err.max()])
            qa['local'][label][k]=dict(median=m,p95=p95,maximum=mx,n=err.size,passed=(m<=.0625 and p95<=.25 and mx<=1))
    qa['recovery_gate']=qa['candidate_product_max_ulp']<=1 and all(v['passed'] for group in qa['local'].values() for v in group.values())
    np.savez_compressed(OUT/'B36-sites.npz',ids=np.array(ids),units=np.array(us),GUA=actual,pre_only=pre,recovered=recovered,estimated_post_BF16=post_bits)
    return ids,actual,pre,recovered,qa


def pair_values(x,y):
    g,u,a=x;h,v,b=y
    gate1=g*expit(g);gate2=h*expit(h)
    gate=(gate1-gate2)*(u+v)/2;value=(u-v)*(gate1+gate2)/2
    return [float(gate),float(value),float((a-b)-gate-value)]


def site_rows(spec,qs,ids,actual,pre,recovered,qa):
    prior_rows={r['case_id']:r for r in lines(prior.OUT/'case_results.jsonl') if r['kind']=='white'}
    lookup={k:i for i,k in enumerate(ids)};tok=Tokenizer.from_file(str(MDL/'tokenizer.json'));rows=[]
    check_equal=0;check_answer=0
    for fid in spec['calibration']+spec['evaluation']:
        old=prior_rows[fid];by={(q['arm'],q['frame']):q for q in qs.values() if q['family_id']==fid}
        assert len(by)==8
        data=[];prefix_ok=True;source_aligned=True
        for f in (0,1):
            groups={}
            for a in ARMS:
                q=by[a,f];sites=q['token_sites']
                assert sites==[q['noun_span'][-1],q['attribute_position'],len(q['input_ids'])-1]
                j=lookup[q['case_id']];new=actual[j,-1,:10,2];ref=old['A'][old['arms'].index(a)][f]
                assert np.array_equal(new,ref);check_answer+=1
            for name,(a,b) in CONTRASTS.items():
                q,p=by[a,f],by[b,f];j,k=lookup[q['case_id']],lookup[p['case_id']]
                same_prefix=[];aligned=[];tokens=[]
                for s,(l,r) in enumerate(zip(q['token_sites'],p['token_sites'])):
                    one,two=q['input_ids'],p['input_ids']
                    common=one[:l+1]==two[:r+1];same_prefix.append(common)
                    aligned.append(l==r and one[l]==two[r])
                    tokens.append([tok.decode([one[l]]),tok.decode([two[r]])])
                    if common:
                        check_equal+=1;prefix_ok &= bool(np.array_equal(actual[j,s,:10],actual[k,s,:10]))
                prefix_ok &= same_prefix[0]
                if name=='source':source_aligned &= all(aligned)
                delta=actual[j,:,0,:].astype(float)-actual[k,:,0,:]
                before=pre[j,:,0,:].astype(float)-pre[k,:,0,:]
                groups[name]=dict(ids=[q['case_id'],p['case_id']],native=delta.tolist(),pre=before.tolist(),block_correction=(delta-before).tolist(),
                    factor_terms=[pair_values(x.astype(float),y.astype(float)) for x,y in zip(actual[j,:,0],actual[k,:,0])],
                    observed_values=[actual[j,:,0].tolist(),actual[k,:,0].tolist()],estimated_values=[recovered[j,:,0].tolist(),recovered[k,:,0].tolist()],
                    prefix_identical=same_prefix,aligned=aligned,token_text=tokens,sites=[q['token_sites'],p['token_sites']],
                    first_nonzero=next((s for s in range(3) if delta[s,2]!=0),None),
                    first_one=next((s for s in range(3) if abs(delta[s,2])>=1),None))
            data.append(groups)
        primary=bool(fid in spec['evaluation'] and old['eligible'] and prefix_ok and source_aligned)
        rows.append(dict(case_id=fid,noun=old['noun'],phase=old['phase'],previous_eligible=old['eligible'],primary=primary,
             reasons=old['reasons'],prefix_ok=prefix_ok,source_aligned=source_aligned,frames=data))
    qa.update(identical_prefix_comparisons=check_equal,prior_answer_rows_exact=check_answer,
        families_with_prefix_mismatch=[r['case_id'] for r in rows if not r['prefix_ok']],families_unaligned=[r['case_id'] for r in rows if not r['source_aligned']])
    return rows


def inventory(qs):
    tok=Tokenizer.from_file(str(MDL/'tokenizer.json'))
    exact=defaultdict(set)
    for dr in [WHITE,GREEN,ONSET,TRANSFER]:
        for q in lines(dr/'questions.jsonl'):
            if 'input_ids' in q and 'prompt' in q:exact[q['prompt'],tuple(q['input_ids'])].add(dr.name)
    gf=defaultdict(list)
    for q in qs.values():gf[q['family_id'],q['frame']].append(q)
    cells=Counter();designs=[]
    for (fid,f),group in gf.items():
        by={q['arm']:q for q in group};base=by['recall'];raw=tok.decode(base['input_ids'],skip_special_tokens=False)
        assert raw.count(base['prompt'])==1 and tok.encode(raw,add_special_tokens=False).ids==base['input_ids']
        for record,a in [('pending','recall'),('white','copy'),('gray','foil')]:
            for cue,b in [('general','recall'),('recorded','copy')]:
                row=by[a]['prompt'].splitlines();row[2]=by[b]['prompt'].splitlines()[2]
                text='\n'.join(row);enc=tok.encode(raw.replace(base['prompt'],text),add_special_tokens=False).ids
                hits=sorted(exact.get((text,tuple(enc)),set()))
                key=record+'/'+cue;cells[key]+=bool(hits)
                designs.append(dict(family_id=fid,frame=f,cell=key,sources=hits,prompt=text,input_ids=enc))
    greenq=lines(GREEN/'questions.jsonl');gr={r['case_id']:r for r in read(GREEN/'case_results.json')}
    excluded=read(prior.OUT/'roster.json');g_fam=defaultdict(list)
    for q in greenq:g_fam[q['family_id']].append(q)
    kept=[];matched=[];qualified=[]
    for fid,g in g_fam.items():
        if fid in excluded['index_offsets'] or any(prior.label(q['noun']) in excluded['index_names'] for q in g):continue
        kept.append(fid);by={(q['arm'],q['frame']):gr[q['case_id']] for q in g}
        if len(by)!=8:continue
        if not all(r['correct'] for r in by.values()):continue
        if len({by[a,f]['tokens'][0] for a in ('recall','copy') for f in (0,1)})!=1:continue
        qualified.append(fid)
        if by['shape',0]['tokens'][0]==by['shape',1]['tokens'][0] and by['shape',0]['output']==by['shape',1]['output']:matched.append(fid)
    shape=[r for r in read(SHAPES/'case_results.json')['open_white'] if r['case_id'] in qs and r['arm']=='shape']
    green_gate=read(GREEN/'conclusion.json')
    save(OUT/'material-capacity.json',dict(crossed_rows=designs,green_nonindex=sorted(kept),green_joint=sorted(qualified),
        green_stable=sorted(matched),shape_source=[{k:r[k] for k in ('case_id','independent_shape_truth')} for r in shape]))
    return dict(per_cell=len(gf),cell_hits=dict(cells),green_parent_joint=green_gate['joint_families'],green_parent_total=green_gate['family_count'],
        green_original_gate=green_gate['passed'],green_nonindex=len(kept),green_joint=len(qualified),green_stable=len(matched),
        green_verified_new=read(GREEN_CAP/'conclusion.json')['accepted_formal_new_families'],
        shape_truth_flags=dict(Counter(str(r['independent_shape_truth']) for r in shape)))


def measures(panel):
    out={}
    for name in CONTRASTS:
        frames=[r['frames'][f][name] for r in panel for f in (0,1)]
        if not frames:continue
        d=np.asarray([f['native'] for f in frames]);pre=np.asarray([f['pre'] for f in frames])
        filt=lambda v:{s:int((v==i).sum()) for i,s in enumerate([*SITES,'none'])}
        earliest={k:filt(np.asarray([f[k] if f[k] is not None else 3 for f in frames])) for k in ('first_one','first_nonzero')}
        ds=d.reshape(-1,2,3,3);prod=ds[:,0,:,2]*ds[:,1,:,2]
        outcome=dict(n=len(panel),first_sites=earliest,
            opposed_frames=(prod<0).sum(0).tolist(),same_sign_frames=(prod>0).sum(0).tolist(),tied_frames=(prod==0).sum(0).tolist(),
            median_abs_native=np.median(np.abs(d),axis=0).tolist(),median_abs_pre=np.median(np.abs(pre),axis=0).tolist(),
            median_abs_block_correction=np.median(np.abs(d-pre),axis=0).tolist(),
            wording_interaction_A=(ds[:,1,:,2]-ds[:,0,:,2]).tolist(),
            pre_native_opposite=((d*pre)<0).sum(0).tolist(),attr_answer_same=int((d[:,1,2]*d[:,2,2]>0).sum()),
            attr_answer_opposite=int((d[:,1,2]*d[:,2,2]<0).sum()),attr_answer_ties=int((d[:,1,2]*d[:,2,2]==0).sum()))
        terms=np.asarray([v['factor_terms'] for v in frames])
        outcome['gate_term_larger']=(np.abs(terms[:,:,0])>np.abs(terms[:,:,1])).sum(0).tolist()
        outcome['value_term_larger']=(np.abs(terms[:,:,1])>np.abs(terms[:,:,0])).sum(0).tolist()
        out[name]=outcome
    return out


def compute():
    plan=read(OUT/'protocol.json');spec=plan['analysis']['selection']
    assert digest(plan)==read(OUT/'registration.json')['plan_sha'] and file_sha(SCRIPT)==spec['code'][SCRIPT.name]
    qby={q['case_id']:q for q in lines(WHITE/'questions.jsonl') if q['family_id'] in spec['eligible']}
    assert len(qby)==272
    with threadpool_limits(limits=4):ids,actual,pre,est,qa=get_fields(spec,qby)
    rows=site_rows(spec,qby,ids,actual,pre,est,qa)
    material=inventory(qby)
    result=dict(primary=measures([r for r in rows if r['primary']]),all_open=measures(rows),technical=qa,material=material,
        formal_gate=False,gpu_seconds=0,missing='Missing crossed instruction/evidence cells, independent shape truth and additional colour fields are separate from measured observations.')
    save(OUT/'conclusion.json',result)
    write_questions(OUT/'case_results.jsonl',rows);write_questions(OUT/'questions.jsonl',[qby[i] for i in ids])
    lib=HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    template=VIEW.read_text(encoding='utf8').replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    display=dict(rows=rows,questions=qby,contrasts=CONTRASTS,qa=qa['recovery_gate'])
    (OUT/'source-sites-3d.html').write_text(template.replace('__DATA__',json.dumps(display,ensure_ascii=False,allow_nan=False).replace('</','<\\/')),encoding='utf8')
    print('Checked',len(ids),'rows; gate',qa['recovery_gate'],'shape truth',material['shape_truth_flags'],'primary',sum(r['primary'] for r in rows),flush=True)


def archive():
    assert not read(OUT/'browser-check.json')['errors']
    files={'protocol.json':'protocol','questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results',
        'runtime.log':'log','B36-sites.npz':'native_field','source-sites-3d.html':'derived','material-capacity.json':'reproducibility'}
    for n in ['centre-search.json','registration.json','preflight.json','browser-check.json']:files[n]='reproducibility'
    for p in (SCRIPT,VIEW,HERE.parent/'gpt5_temp/check_u6198_sites.cjs'):
        shutil.copyfile(p,OUT/p.name);files[p.name]='script' if p==SCRIPT else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in files.items()]))
    center=Center(CENTER,TOKEN_FILE);assert_closed(center);cli=Client(CENTER,token_file=TOKEN_FILE)
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json','completed',
        '三测点实测、原参数诊断、恢复误差及反例分别保留，并保留缺少的交叉材料。')
    readback(center,OUT,RUN,receipt);print('Verified',len(receipt['artifacts']),flush=True)


if __name__=='__main__':
    checked_dir(OUT,256*2**20,operation='三位置来源门值及残差复算')
    {'search':search,'register':register,'compute':compute,'archive':archive}[sys.argv[1]]()
