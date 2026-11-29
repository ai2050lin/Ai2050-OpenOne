"""Preregistered genus-separated, weighted survey of actual complete colour answers."""
from collections import Counter,defaultdict
from functools import partial
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile,ZIP_DEFLATED
import os
import sys
import numpy as np
from scipy.special import softmax
from scipy.stats import t as student_t
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
from flower_population_panel import OUT,BASE,REF,USDA,read,rows,save,file_sha,digest,COLORS,rank,checked_dir
import flag_corner_qwen as F
from real_object_color_material import write_lines
from deploy.test_archive_client import runtime_identity
from shared.dist_protocol.test_archive import validate_plan
B,P,S=F.B,F.P,F.S
ENTRY=ROOT/'tests/gpt5/flower_population_qwen.py'
METHOD='flower-stratified-unaided-coverage.v1'
FRAMES=['Consider a flowering plant identified as {name}. A botanist is preparing a reference for its appearance in natural daylight. For its open flowers at the usual flowering stage, which basic color is most typical?',
        'The specimen label in a botanical collection reads {name}. The field that needs completing is the usual visible hue of its blossoms at flowering. What basic color belongs in that field?',
        'An editor is checking a field guide entry for {name}. Imagine an ordinary wild specimen with its flowers open under daylight. Give the basic color an observer would typically record for the flowers.',
        'A surveyor records the plant {name} at flowering. The survey distinguishes the blossoms from fruit, stems and foliage. Which single basic hue would usually describe the blossoms?']
RULE=dict(frame='Complete input census DOI 10.5281/zenodo.19130722. Target the old species-hashed held frame with usable two-word names, single basic flower reference, no genus in four preceding model panels (including reserved items). Reference-only train supplies all external predictions; prior-exposed genera, missing, divergent or irregular identities remain in denominator accounting. The global population includes those unavailable for model scoring. Donors may be congeners of a held name, and never the held name. Source agreement need not imply independent observations.',
 sample='Fixed seed 3149, partition whole genera by keyed hash parity. In each partition and each source grade draw 96 species without replacement, stratifying by reference hue and annotated genus size (<10 vs >=10). Per stratum allocate up to 2 then proportionately allocate remaining places via largest N/(n+1); sample smallest independent pseudorandom hashes. Weight N/n for conditional partition inference. Latin colour-root cue, genus donors, grade, English common name and name word frequency recorded. Supplemental 20 distinct genera per partition with a pair of other species of differing hue, no Latin cue. Keep separate from weighted estimate. USDA exact non-synonym species and unique cue-free common name, unambiguous within this source. Up to 16 randomly ranked representative names with such aliases per partition are asked again with common wording. Alias coverage and scores separate. Sources and taxonomic uncertainty limit interpretation.',
 controls='Compare exact complete greedy output with three frozen external modes. Global Laplace and congeneric counts with 11 global pseudo-observations. Spelling uses 11 nearest character 2-4 gram TF-IDF epithets outside genus among reference donors (lexical tie-breaking), add global prior. Softmax of logsumexp over disjoint first-token colour forms gives a conditional 11-colour distribution; report its log loss, Brier and 5-bin calibration error separately from full-vocabulary greedy. Report exact, normalized colour with natural EOS, decodes up to 12 tokens. No displayed answer word, apart from possible natural cues in names.',
 gate='Each of two scientific-name frames: weighted complete correctness >=.55, basic colour plus EOS >=.90, Kish effective n>=75 overall, >=30 per source grade, >=40 sampled genera. Gain >.05 over each external baseline with simultaneous 99% lower confidence >0 (Bonferroni 3 controls, genus-cluster sandwich; ignore FPC), nonnegative gain vs genus within both grades. Conditional colour ECE <=.20 and no greater Brier loss than genus. Supplemental 20 distinct genus pairs, >=60% both correct and >=3 hues. Discovery failure keeps confirm unopened. Common-name results descriptive. Precision/planning: effective independent n from actual frozen weights, nominal 95% worst-case width and 80%-power detectable difference for paired signed outcomes (variance <=1). Actual clustering may widen. No generalization to disputed, absent or excluded targets. Report partition weights and bounds if other partition unopened.',
 mechanism='No on-the-fly feature selection. Upstream candidate discovery and new independent causal confirmation require both behavior gates. Prior calibration nodes B28/H21 (table retrieval), B26/H36 and B39 shared/unique green-gray units are recorded as hypotheses only. Later edits require predeclared location, sign, reconstructed native baseline, control residual L2 0.95–1.05 of intervention, exact native recovery, full-vocabulary side effects. No causal graph from B39 values by themselves.')
BASELINES=('global_prior','genus','spelling')
def versions():
    return F.versions()|{f'tests/gpt5/{n}':file_sha(ROOT/'tests/gpt5'/n) for n in ('flower_population_panel.py','flower_population_qwen.py')}

def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,2*2**30,operation='冻结物种颜色的模型原题、基线及样本量')
    m=read(OUT/'material.json');panel=read(OUT/'panel.json')
    assert m['panel_sha']==digest(panel) and m['frame_sha']==file_sha(OUT/'frame.jsonl.gz')
    aliases=set();power={}
    for st in ('discovery','confirm'):
        rep=[r for r in panel if r['panel']=='representative' and r['stage']==st]
        eligible=sorted([r for r in rep if r['alias']],key=lambda r:rank('alias',r['name']))
        aliases.update(r['name'] for r in eligible[:16])
        for grade in ('all','one source','corroborated'):
            rs=[r for r in rep if grade=='all' or r['grade']==grade]
            w=np.array([1/r['inclusion'] for r in rs]);neff=w.sum()**2/(w@w)
            power[st+'/'+grade]=dict(n=len(rs),genera=len({r['genus'] for r in rs}),represented=float(w.sum()),effective=float(neff),nominal95_halfwidth=.98/np.sqrt(neff),paired_mde_80pct_two_sided_05=2.802/np.sqrt(neff))
    tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True);qs=[]
    for r in panel:
        for form in (['latin','common'] if r['name'] in aliases else ['latin']):
            name=r['name'] if form=='latin' else r['alias']['text']
            for fr in (0,1):
                fid=fr+2*int(r['stage']=='confirm');prompt=FRAMES[fid].format(name=name)+'\nAnswer with just one basic English color word in lowercase, without punctuation.'
                chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True);i=chat.index(name,chat.index(prompt));ix=[j for j,(a,b) in enumerate(enc.offset_mapping) if a<i+len(name) and b>i]
                assert ix
                qs.append(dict(case_id='/'.join([r['stage'],r['panel'],r['name'],form,str(fr)]),family_id=r['genus'],cohort=r['stage'],stage=r['stage'],panel=r['panel'],noun=r['name'],form=form,display=name,grade=r['grade'],cell=r['cell'],weight=1/r['inclusion'] if r['panel']=='representative' else None,frame=fr,part='open flower',position='last prompt token',source='name only',card=None,color=r['color'],expected=r['color'],lexical=r['lexical'],distribution=r['distribution'],refs=r['refs'],prompt=prompt,actual_input=chat,input_ids=list(enc.input_ids),entity_tokens=ix))
    write_lines(OUT/'questions.jsonl',qs);h=file_sha(OUT/'questions.jsonl');old=read(F.OUT/'plan.json');v=versions()
    settings=dict(rules=RULE,versions=v,power=power,panel_sha=m['panel_sha'],frame_sha=m['frame_sha'],parent=read(OUT/'history.json')['parents'][0],choices=old['analysis']['selection']['choices'],width=16*((max(len(q['input_ids']) for q in qs)+S.CAP+15)//16),batch=8,chunk=128)
    assert len(set(sum(settings['choices'],[])))==sum(map(len,settings['choices']))
    plan=old|dict(title='按抽中概率还原物种分布：Qwen 无资料花色能否超过同属与种加词基线',objective='在有单一花色参照的独立物属抽样中，物种名称给模型的额外预测收益有多大？',hypothesis='如果模型稳定提取具体物种花色，两种问法应超出同属参照与拼写，并能分开同属异色对。',alternatives=RULE['controls'],principle=RULE['sample'],criteria=RULE['gate'],family_ids=['real-object-color','plant-species-color','probability-sample-flower-naming'],entrypoint_sha256=file_sha(ENTRY),execution_args=['collect'],
        dataset=old['dataset']|dict(id='weighted-blossom-identity-3149',case_count=len(qs),content_sha256=h,questions_file_sha256=h,split_manifest_sha256=m['frame_sha'],exposure=RULE['frame']),
        acquisition=old['acquisition']|dict(entrypoint_sha256=file_sha(ENTRY),inputs_sha256=digest([q['input_ids'] for q in qs]),questions_file_sha256=h,code_sha256=digest(v),environment_sha256=digest(runtime_identity()),generation=dict(script_args=['collect'],greedy=True,max_new_tokens=S.CAP,thinking=False,batch=8,width=settings['width']),capture=dict(layers=[39],readouts=['last prompt token'],boundary='Complete native BF16 G/U/A, post-attention and final residual; all generated token IDs, unrestricted argmax and full-vocab log partition, 11 first-token colour groups. Upstream raw fields conditional on separate mechanism study.')),
        analysis=dict(method_version=METHOD,selection=settings,code_sha256=digest(v),scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results','native_field']))
    validate_plan(plan);save(OUT/'plan.json',plan);print('frozen',len(qs),settings['width'],power,flush=True)

def metrics(rs):
    w=np.array([r['weight'] for r in rs]);den=w.sum();w=w/den;n_eff=1/(w@w)
    y=np.array([COLORS.index(r['expected']) for r in rs]);correct=np.array([r['correct'] for r in rs])
    probs=softmax(np.array([r['color_scores'] for r in rs]),axis=1);one=np.eye(len(COLORS))[y]
    summary={};base=[]
    for k in ('model',*BASELINES):
        p=probs if k=='model' else np.array([r['distribution'][k] for r in rs])
        hit=p.argmax(1)==y;conf=p.max(1);ece=0
        for n in range(5):
            loc=(conf>=n/5)&(conf<((n+1)/5) if n<4 else conf<=1);ece+=abs(np.sum(w[loc]*(hit[loc]-conf[loc])))
        summary[k]=dict(top=float(w@hit),logloss=float(-w@np.log(np.maximum(p[np.arange(len(rs)),y],1e-30))),brier=float(w@np.sum((p-one)**2,axis=1)),ece=float(ece))
        if k!='model':base.append(hit)
    delta=correct[:,None].astype(float)-np.stack(base,axis=1);mean=w@delta
    groups=defaultdict(lambda:np.zeros(3))
    for i,r in enumerate(rs):groups[r['family_id']]+=w[i]*(delta[i]-mean)
    g=len(groups);se=np.sqrt(g/max(g-1,1)*np.sum(np.stack(list(groups.values()))**2,axis=0))
    lower=mean-student_t.ppf(1-.01/3,max(g-1,1))*se
    return dict(n=len(rs),genera=g,weight_sum=float(den),effective=float(n_eff),hits=int(correct.sum()),accuracy=float(w@correct),formatted=float(w@np.array([r['word'] in COLORS for r in rs])),colour_mass=float(w@np.array([r['colour_mass'] for r in rs])),scores=summary,gain=dict(zip(BASELINES,mean.tolist())),lower99=dict(zip(BASELINES,lower.tolist())))

def evaluate(records):
    frames=[]
    for f in (0,1):
        rs=[r for r in records if r['frame']==f];rep=[r for r in rs if r['panel']=='representative' and r['form']=='latin']
        details={k:metrics([r for r in rep if k=='all' or r['grade']==k]) for k in ('all','one source','corroborated')}
        a=details['all'];pairs=defaultdict(list)
        for r in rs:
            if r['panel']=='contrast':pairs[r['family_id']].append(r)
        assert len(pairs)==20 and all(len(v)==2 and v[0]['expected']!=v[1]['expected'] for v in pairs.values())
        both=sum(all(r['correct'] for r in v) for v in pairs.values());aliases=[r for r in rs if r['form']=='common']
        latin={r['noun']:r for r in rep};diag={}
        for k,pool in [('root cue',[r for r in rep if r['lexical']]),('no root cue',[r for r in rep if not r['lexical']])]:
            if pool:diag[k]=metrics(pool)
        checks=dict(coverage=a['effective']>=75 and a['genera']>=40 and min(details[k]['effective'] for k in ('one source','corroborated'))>=30,
                    exact=a['accuracy']>=.55,format=a['formatted']>=.90,advantage=min(a['gain'].values())>.05 and min(a['lower99'].values())>0,
                    within_grade=min(details[k]['gain']['genus'] for k in ('one source','corroborated'))>=0,
                    calibration=a['scores']['model']['ece']<=.20 and a['scores']['model']['brier']<=a['scores']['genus']['brier'],
                    paired=both>=.60*len(pairs) and len({r['expected'] for v in pairs.values() for r in v})>=3)
        frames.append(dict(frame=f,estimates=details,lexical=diag,pairs=len(pairs),both=both,alias_n=len(aliases),alias_hits=sum(r['correct'] for r in aliases),same_latin_hits=sum(latin[r['noun']]['correct'] for r in aliases),checks=checks,passed=all(checks.values())))
    return dict(frames=frames,passed=all(x['passed'] for x in frames))

def collect():
    import torch
    from safetensors import safe_open
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);root=qp.parent;w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),2*2**30,operation='代表性物种名与真实花色')
    plan=read(root/'protocol.json');s=plan['analysis']['selection'];qs=rows(qp);rid=read(root/'review.json')['server_run_id']
    assert s['versions']==versions() and digest(plan)==read(root/'preflight.json')['plan_sha256'] and file_sha(qp)==plan['dataset']['content_sha256']
    assert file_sha(OUT/'frame.jsonl.gz')==s['frame_sha'];P.checked_model_snapshot()
    rep=dict(run=rid,state='running',gates={});rec=[];art={'sources.zip':'reproducibility'}
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for n in s['versions']:z.write(ROOT/n,n)
        for n in ('material.json','history.json','panel.json','frame.jsonl.gz'):z.write(OUT/n,n)
        z.write(REF,'flower-references.jsonl.gz');z.write(USDA/'name-source.json','alias-source.json')
    def flush():
        write_lines(w/'case_results.jsonl',rec);save(w/'conclusion.json',rep);save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=k,retention='important') for n,k in art.items()]))
    flush()
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode(),patch.object(S,'WIDTH',s['width']),patch.object(S,'BATCH',s['batch']):
        m=Engine()
        try:
            for st in ('discovery','confirm'):
                if st=='confirm' and not rep['gates']['discovery']['passed']:break
                group=[r for r in qs if r['stage']==st];stage=[]
                for i in range(0,len(group),s['chunk']):
                    key=st+'-'+str(i);batch=[q|dict(cohort=key) for q in group[i:i+s['chunk']]];name=key+'-B39.npz';ck=w/(key+'.checkpoint.json')
                    if ck.is_file():
                        cached=read(ck);assert cached['run']==rid and cached['plan_sha']==digest(plan) and file_sha(w/name)==cached['field_sha'] and [r['case_id'] for r in cached['results']]==[q['case_id'] for q in batch]
                        rr=cached['results']
                    else:
                        native,rr,name=S.strict_generate(m,batch,s,w);partitions=[];tops=[]
                        for c in native:
                            logits=m.logits(c['y'].cuda())[:len(c['rows'])].float();partitions.extend(logits.logsumexp(-1).tolist());tops.extend(logits.argmax(-1).tolist())
                        assert tops==[r['first_token_id'] for r in rr]
                        for q,r,lz in zip(batch,rr,partitions,strict=True):
                            r.update({k:q[k] for k in ('form','stage','panel','display','grade','cell','weight','distribution','lexical')})
                            v=r['output'].strip().casefold() if r['eos'] else None;r['word']='gray' if v=='grey' else v;r['correct']=r['word']==r['expected'];r['first_log_z']=lz
                            r['colour_mass']=float(np.exp(np.logaddexp.reduce(r['color_scores'])-lz));assert r['colour_mass']<=1.00002
                        tmp=ck.with_suffix('.partial');save(tmp,dict(run=rid,plan_sha=digest(plan),field_sha=file_sha(w/name),results=rr));tmp.replace(ck);del native
                    stage.extend(rr);rec.extend(rr);art[name]='native_field';flush();print('checkpoint',st,len(stage),'/',len(group),flush=True)
                rep['gates'][st]=evaluate(stage);flush()
        finally:m.close()
    seen={r['case_id'] for r in rec}
    for q in qs:
        if q['case_id'] not in seen:rec.append({k:q[k] for k in ('case_id','stage','family_id','noun','form','grade','panel','expected','frame')}|dict(missing='发现行为门未过，独立物属与新句式未开封。'))
    rep.update(state='completed',prepared=len(qs),measured=len(seen),unopened=len(qs)-len(seen));flush()

if __name__=='__main__':{'freeze':freeze,'collect':collect}[sys.argv[1]]()
