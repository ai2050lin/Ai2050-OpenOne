"""Prospective completion of the three botanical groups crossed with the six original wordings."""
from collections import Counter
from functools import partial
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlencode
from zipfile import ZipFile,ZIP_DEFLATED
import os
import shutil
import sys
import numpy as np
from flower_rectangle_qwen import FRAMES,ROOT,MAT,OUT as BASE,B,P,S,STAGES,versions as prior_versions
from flower_rectangle_material import read,rows,save,file_sha,digest,checked_dir,validate_plan,Client,runtime_identity,write_lines,COLORS
from flower_cross_statistics import forecast,analyze,has_cue,SHAPES

D=BASE.parent/'flower_genus_frame_cross_v1';ENTRY=Path(__file__).resolve();METHOD='flower-genus-cross-frame.v1'
RULE=dict(scope='The same 72 matched real quartets, disjoint genus and epithet IDs across families. Every family receives exactly the six original English frames, equal-position lengths across its four cells. 1728 total slots, 576 legacy free outputs, only 1152 new prompts. Prior behavior, stage allocation, aggregate and exceptions were seen. Recombine unmeasured pairs; neither independent new species nor untouched wordings. No outputs used to pick a frame, a stem, head, neuron, endpoint or threshold during this run.',
    split='Verify authoritative parent receipts and item hashes. Match the entire rendered prompt, model and tokenizer snapshot and exact input token IDs to previously measured case IDs. Retain references to the raw B39 arrays for all 576, no old forwards. Run all new gaps with parent BF16/CUDA engine, same width, batching and decoding to EOS / cap 12; previous source discovery also has previously reconstructed B28/H6 values for some older rows. Capture final B39 complete G,U,A,post,y and native H6 128-channel output plus source pV and probabilities during the first step of new inputs. No interventions; these fields are observations.',
    estimands='Binary strict genus, strict epithet, mixed, flat, diagonal and unformatted; actual complete word changes, correct flower colour and conditional eleven-colour total variation, using unchanged four-cell parent metrics. Preselected previously observed gap is confirm cohort frame index 3 minus reserve cohort frame index 5. Decompose the gap exactly as the average within-cohort wording difference and average within-wording cohort difference. Their difference >.05 (or <-.05) and stratified whole-family 99% bootstrap CI wholly positive (or negative) establishes directional dominance in these groups. Also report difference-of-differences and complete 3 by 6 table. The two-way balanced sums of squares over families and frames decompose outcome variation; one observation per cell leaves interaction and idiosyncrasy combined. No claim about the population of all paraphrases.',
    forecasts='Register before opening gaps. Old 144 family-frame cells only for fitting. Generate and hash a probability vector over six shape classes for each of all 288 missing cells before GPU access. Global uses smoothed other-family frequencies; family pulls two known shapes toward two global pseudo-observations; frame effects from other families compare that frame against its own old paired frame mean, shrink by .75. Compare global, frame-only, family-only and family+frame. Separately ridge regression lambda=12 on standardized independent donor genus and epithet TV, log-frequency proxy differences, token lengths and cue indicator; exclude that whole target family in training, clip probability min .005 and normalize. Compare external alone and plus wording; these predict without target-family Qwen answers. Score multiclass Brier (lower better), and single-class pure genus and mixed loss. Known-family gate: family+frame improves >=.02 over both global and frame-only with lower family-bootstrap 99% >0 for each. For new entities/new wordings, the transferable external-only predictor must improve >=.02 over global with lower 99% >0 before external validation. Report all other pairwise controls including the incremental frame effect; never infer new-object generalization from a family intercept. Specific neural hypothesis and edits require a separate new-object and independent-wording gate.',
    controls='Fixed open-flower organ, unchanged reference labels and source grades. Score per database agreement, cue listed by former prefix rule plus coccin/punice/sanguin/atropurpur/caesi/argent/auranti/croce/ferrugin; do not drop cue families. Distinguish actual full word and EOS versus restricted first-token probabilities. Include prior-derived congeneric/global/epithet and exchange-identity baselines, F4/F6 are complete wording bundles with different token positions. Cohorts were constructed, not randomized. Reference truth is external metadata; not a surrogate neural label.',
    power='72 family clusters, 24 per cohort; frames are fixed conditions. Conditional nominal SE for a bounded paired difference with SD .5 is .5/sqrt(72)=.059; for a two-cohort difference with 24 each, .5*sqrt(2/24)=.144. With two-sided .01 and .80 power these correspond to about .20 and .49 effect units under those assumptions. Report observed family-bootstrap uncertainty. Large differences are resolvable; lack of dominance does not imply equality. Single GPU, 3 GiB disk planning, 96-token width, 192 new rows per checkpoint and logging each <=8 model blocks. Preserve provenance, failures and all contrasts.')

def versions():
    return prior_versions()|{n:file_sha(ROOT/n) for n in ('tests/gpt5/flower_genus_frame_cross.py','tests/gpt5/flower_cross_statistics.py')}

def freeze(token):
    from transformers import AutoTokenizer
    checked_dir(D,3*2**30,operation='冻结属名与六问法交叉的材料和模型身份')
    client=Client(token_file=token);hist=read(BASE/'reserve-transfer/next-frame-history.json')
    found=client.request('/runs?'+urlencode(dict(method=METHOD,limit=20)))
    if found['total']:raise RuntimeError('Registered matching method exists; inspect and reuse before running')
    parents=[];cache={}
    for phase,ackpath in [('cross',BASE/'review-receipt.json'),('reserve',BASE/'reserve-transfer/closeout.json')]:
        a=read(ackpath);w=ROOT/a['work'];ack=client.request('/runs/'+a['run']+'/receipt?verify=true')
        assert ack['readback_verified'] and not ack['missing_core_roles'] and ack['receipt_sha256']==a['receipt']
        assert any(x['run']==a['run'] and x['manifest']==ack['manifest_sha256'] for x in hist['parents'])
        files={v['name']:v['sha256'] for v in ack['artifacts'] if v['name'] in ('protocol.json','questions.jsonl','case_results.jsonl','conclusion.json') or v['name'].endswith('-B39.npz')}
        assert all(file_sha(w/f)==v for f,v in files.items());pars=read(w/'protocol.json')['acquisition'];parents.append(dict(run=a['run'],work=a['work'],receipt=a['receipt'],files=files,model=pars['model_snapshot'],tokenizer=pars['tokenizer_sha256']))
        measured={r['case_id']:r for r in rows(w/'case_results.jsonl') if 'output' in r};pointers={}
        for f in files:
            if f.endswith('.npz'):
                with np.load(w/f) as z:
                    for i,k in enumerate(z['ids'].tolist()):pointers[k]=[f,i]
        assert set(pointers)==set(measured)
        for q in rows(w/'questions.jsonl'):
            case=q['case_id']
            if case not in measured:continue
            assert case not in cache;cache[case]=dict(run=a['run'],case=case,raw=pointers[case],input_sha=digest(q['input_ids']),text_sha=digest(q['actual_input']))
    assert len(cache)==576 and len({(p['model'],p['tokenizer']) for p in parents})==1
    panel=read(MAT/'panel.json');tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True);qs=[];inputs=set()
    for fam in panel:
        stage=fam['stage'];callback=STAGES.index(stage)
        for f,frame in enumerate(FRAMES):
            spans=set()
            for c in fam['cells']:
                prompt=frame.format(name=c['name'])+'\nReply with one lowercase English basic color word only, without punctuation.'
                chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                seq=tok(chat,add_special_tokens=False,return_offsets_mapping=True);lo=chat.index(c['name'],chat.index(prompt));mid=lo+len(c['genus'])
                idx=lambda x,y:[i for i,(a,b) in enumerate(seq.offset_mapping) if a<y and b>x]
                g=idx(lo,mid);e=idx(mid+1,lo+len(c['name']));ids=list(seq.input_ids);spans.add((tuple(g),tuple(e),len(ids)));h=digest(ids);assert h not in inputs;inputs.add(h)
                old=cache.get('/'.join([stage,fam['id'],str(f%2),c['name']])) if f//2==callback else None
                if f//2==callback:assert old and (h,digest(chat))==(old['input_sha'],old['text_sha'])
                qs.append(dict(case_id=f"{fam['id']}/F{f+1}/{c['name']}",stage=stage,cohort=stage,family_id=fam['id'],noun=c['name'],genus=c['genus'],epithet=c['epithet'],i=c['i'],j=c['j'],frame=f,part='open flower',position='last prompt token',source='species name only',card=None,color=c['color'],expected=c['color'],grade=c['grade'],refs=c['refs'],cue=has_cue(c['name']),distribution=c['distribution'],truth_shape=fam['truth_shape'],informative=fam['informative'],g_positions=g,e_positions=e,input_ids=ids,actual_input=chat,prompt=prompt,legacy=old))
            assert len(spans)==1
    assert len(qs)==1728 and sum(q['legacy'] is None for q in qs)==1152
    refs=dict(parents=parents,search=hist,latest_exact=found['total'],panel_sha=file_sha(MAT/'panel.json'))
    save(D/'parents.json',refs);write_lines(D/'questions.jsonl',qs);p=read(BASE/'plan.json');old=p['analysis']['selection'];v=versions();h=file_sha(D/'questions.jsonl');s=dict(rules=RULE,versions=v,parents=file_sha(D/'parents.json'),width=old['width'],batch=8,chunk=192,choices=old['choices'])
    assert max(len(q['input_ids']) for q in qs)+S.CAP<=s['width']
    plan=p|dict(title='相同真实植物跨六个问法：分离家族组成、措辞及花色准确性',objective='把此前分属三组的两问完全交叉，只补未见组合，判别家族组成与问法效应，前瞻预测严格随属与混合答词。',principle=RULE['estimands'],criteria=RULE['forecasts']+RULE['estimands'],hypothesis='同一家族过去两问中的答词形状可预测它在其余四问的反应；无该家族模型输出时，独立属先验差和词形特征也有可检验的增益。',alternatives='各属和种加词的实际花色、词根、罕见度，或非加性措辞效应改变输出。',entrypoint_sha256=file_sha(ENTRY),execution_args=['collect'],
        dataset=p['dataset']|dict(id='real-species-six-wordings-fully-crossed',case_count=len(qs),content_sha256=h,questions_file_sha256=h,split_manifest_sha256=digest([(q['case_id'],q['legacy']) for q in qs]),exposure=RULE['scope']),
        acquisition=p['acquisition']|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),questions_file_sha256=h,entrypoint_sha256=file_sha(ENTRY),code_sha256=digest(v),environment_sha256=digest(runtime_identity()),generation=dict(script_args=['collect'],batch=8,width=s['width'],max_new_tokens=S.CAP,greedy=True,new_forward=1152),capture=dict(layers=[28,39],readouts=['final prompt token'],boundary=RULE['split'])),
        analysis=dict(method_version=METHOD,selection=s,code_sha256=digest(v),scoring_sha256=digest(RULE),required_artifact_roles=['questions','results','case_results','native_field']))
    validate_plan(plan);save(D/'plan.json',plan);print('Frozen',len(qs),'slots; 576 identical archived; 1152 unseen.',digest(plan),flush=True)

def generate(m,batch,s,w):
    original=S.forward;field=[];nch=len(batch)//8
    def forward(engine,active,generated,capture):
        if not capture:return original(engine,active,generated,capture)
        real_qkv=engine.qkv;real_attention=engine.attention;calls=0;pending=None
        def qkv(layer,x,angles):
            nonlocal calls,pending
            b,ch=divmod(calls,nch);calls+=1;q,k,v=real_qkv(layer,x,angles)
            if b==28:
                qs=active[ch*8:(ch+1)*8];t=engine.t;pos=t.arange(s['width'],device=x.device);pads=[s['width']-len(r['input_ids']) for r in qs];valid=pos[None,:]>=t.tensor(pads,device=x.device)[:,None]
                p=engine.read(q[:,:,-1:],k,valid[:,None,None,:])[:,6];mask=t.zeros(8,3,s['width'],device=x.device)
                for j,r in enumerate(qs):
                    for loc,indices in enumerate([r['g_positions'],r['e_positions'],[r['e_positions'][-1]+1]]):mask[j,loc,[pads[j]+i for i in indices]]=1
                source=t.einsum('bt,brt,btd->brd',p,mask,v[:,6//engine.groups].float());pending=dict(p=p.cpu().numpy(),source=source.cpu().numpy())
            return q,k,v
        def attention(*args):
            nonlocal pending
            z=real_attention(*args)
            if pending is not None:
                pending['head']=z.reshape(8,s['width'],40,128)[:,-1,6].contiguous().view(engine.t.uint16).cpu().numpy();field.append(pending);pending=None
            return z
        with patch.object(engine,'qkv',qkv),patch.object(engine,'attention',attention):return original(engine,active,generated,capture)
    with patch.object(S,'forward',forward):native,rs,mn=S.strict_generate(m,batch,s,w)
    norms=[]
    for c in native:norms+=m.logits(c['y'].cuda())[:len(c['rows'])].float().logsumexp(-1).tolist()
    assert len(field)==nch
    hn=batch[0]['cohort']+'-H6.npz';np.savez_compressed(w/hn,ids=[r['case_id'] for r in batch],**{k:np.concatenate([a[k] for a in field]) for k in ('p','source','head')})
    for j,(r,q) in enumerate(zip(rs,batch)):
        word=r['output'].strip().casefold() if r['eos'] else None;r.update(word='gray' if word=='grey' else word,raw=[mn,j],head=[hn,j],log_z=norms[j])
    return rs,[hn,mn]

def record(q,r,rid):
    return {k:q[k] for k in ('case_id','family_id','noun','i','j','frame','stage','expected','grade','truth_shape','informative','cue','distribution')}|{k:r.get(k) for k in ('word','output','generated_ids','first_token_id','color_scores','eos','log_z','raw','head')}|dict(source_run=rid)
def collect():
    import torch
    from safetensors import safe_open
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),3*2**30,operation='六种原句式真实缺口采集')
    qs=rows(qp);p=read(qp.parent/'protocol.json');s=p['analysis']['selection'];parents=read(D/'parents.json');rid=read(qp.parent/'review.json')['server_run_id']
    assert file_sha(qp)==p['dataset']['content_sha256'] and s['versions']==versions() and file_sha(D/'parents.json')==s['parents'] and digest(p)==read(qp.parent/'preflight.json')['plan_sha256'] and file_sha(MAT/'panel.json')==parents['panel_sha']
    panel=read(MAT/'panel.json');cache={};art={'sources.zip':'reproducibility','parents.json':'reproducibility','predictions.json':'evidence'};shutil.copyfile(D/'parents.json',w/'parents.json')
    for a in parents['parents']:
        base=ROOT/a['work'];assert all(file_sha(base/n)==h for n,h in a['files'].items());cache[a['run']]={r['case_id']:r for r in rows(base/'case_results.jsonl') if 'output' in r}
    old=[]
    for q in qs:
        o=q['legacy']
        if o:old.append(record(q,cache[o['run']][o['case']]|dict(raw=o['raw']),o['run']))
    new=[q for q in qs if not q['legacy']];pred=forecast(panel,old);save(w/'predictions.json',pred);ph=file_sha(w/'predictions.json')
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for n in versions():z.write(ROOT/n,n)
        z.write(MAT/'panel.json','panel.json')
    measured=list(old);rep=dict(run=rid,state='running',frozen_forecasts=ph,old=len(old),new=0)
    def flush():
        write_lines(w/'case_results.jsonl',measured);save(w/'conclusion.json',rep);save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in art.items()]))
    flush();print('Forecast hash before loading model:',ph,flush=True);P.checked_model_snapshot()
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode(),patch.object(S,'BATCH',8),patch.object(S,'WIDTH',s['width']):
        m=Engine()
        try:
            for i in range(0,len(new),s['chunk']):
                batch=[q|dict(cohort='gap-'+str(i)) for q in new[i:i+s['chunk']]];ck=w/('gap-'+str(i)+'.checkpoint.json')
                if ck.exists():
                    cache1=read(ck);assert cache1['run']==rid and cache1['freeze']==ph and all(file_sha(w/n)==h for n,h in cache1['fields'].items());rs=cache1['rows'];files=list(cache1['fields'])
                else:
                    rs,files=generate(m,batch,s,w);temp=ck.with_suffix('.partial');save(temp,dict(run=rid,freeze=ph,fields={n:file_sha(w/n) for n in files},rows=rs));temp.replace(ck)
                assert [r['case_id'] for r in rs]==[q['case_id'] for q in batch];measured.extend(record(q,r,rid) for q,r in zip(batch,rs));art.update({n:'native_field' for n in files});rep['new']+=len(batch);flush();print('Completed new inputs',rep['new'],'/',len(new),flush=True)
        finally:m.close()
    assert file_sha(w/'predictions.json')==ph
    stats,detail=analyze(panel,measured,pred);save(w/'statistics.json',stats);save(w/'quartets.json',detail);art.update({'statistics.json':'results','quartets.json':'results'})
    rep.update(state='completed',total=len(measured),prediction_gate=stats['unseen_family_gate'],known_family_gate=stats['known_family_gate'],dominance=stats['legacy_primary']);flush()
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    else:collect()
