"""Uncued free generation on new English plant names, with true BF16 residual landmarks."""
from collections import Counter,defaultdict
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile,ZIP_DEFLATED
import os,sys
import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
from fresh_flower_names import D as MATERIAL,GPU,read,save,file_sha,digest,checked_dir,validate_plan
from flag_band_qwen import F,versions as chain_versions
from flag_band_sources import COLORS,rows,write_lines
from deploy.test_archive_client import runtime_identity

ENTRY=ROOT/'tests/gpt5/fresh_flower_qwen.py';D=MATERIAL/'model'
FRAMES=[
    'A field guide has a section for the plant called {name}. Consider the blossoms of this species in ordinary daylight. Which basic colour would most often be recorded for its flowers?',
    'The specimen label gives the plant name as {name}. A botanist records the usual colour of its flowers, viewed in natural light. What single colour term fits that entry?',
    'A gardener is labelling a flowering specimen known as {name}. In daylight, which basic colour is usual for blossoms of this species?',
    'A botany notebook lists a plant by the name {name}. Supply the usual basic colour of its flowers as seen in ordinary daylight.']
RULE=dict(sample='External primary panel and untouched family split already frozen. All 36 discovery plants and their preselected alternative attested names, both new English phrasings. Known references external, no colour in prompt, no answer options. Do not open confirm Qwen outputs unless material pair capacity AND BOTH discovery gates pass. A smaller confirm pair-family count means no confirm forwards even if discovery succeeds. One pair or singleton is independent by botanical family. Distinguish newly named species and previously exposed families.',
    score='Greedy, full vocabulary till EOS or 12 generated tokens. Strict one basic word (trim whitespace, casefold, grey=gray), disagreement, noncolour, mixed and truncated recorded. Score separately two frames, both members of each discordant genus pair, each source-accepted alternative name, agreement and joint correctness. Predictors fixed without any Qwen outputs: empirical whole-pool mode and genus mode (all target plants of BOTH panels excluded, fallback to family then global), empirical family mode, most similar USDA spelling outside targets with character trigram Jaccard and deterministic tie-break, and substitution of the other member’s actual model answer in a pair. Where genus has no donor, record fallback depth. Report name-token and final readout positions individually, including exact sibling length matches. No shape equality claim without matching.',
    gate='For EACH discovery frame, official primary names: >=90% one-word well-formed, >=70% correct, >=12 discordant families with >=60% BOTH correct, advantage >10 percentage points over all controls on identically paired items and one-sided 99% family bootstrap lower bounds positive (10000 draws, fixed seed). For alias equivalence: >=12 different independent families with natural alternate English alias and both names accurate on >=60% in each frame. Diagnostic outcomes retained for smaller samples. Conditional reserve requires all main gates AND previously frozen material gate; neural interventions require new held-out validation and separately frozen candidates/doses. No red-to-green coordinate transfer or colour storage inference.',
    native='Single Qwen3-14B BF16; input includes actual chat template, thinking off. Every block input including embedding and final pre-output residual (41 states), at last token of object name, immediate suffix token and last prompt token. Full B39 gate/up/product and post/final residual at response start, first vocabulary colour scores, all actual generated token IDs. Observe only; no candidate selected from reserve.')

def versions():
    return chain_versions()|{ENTRY.relative_to(ROOT).as_posix():file_sha(ENTRY),'tests/gpt5/fresh_flower_names.py':file_sha(ENTRY.with_name('fresh_flower_names.py'))}
def grams(s):
    s='  '+s.casefold()+'  ';return {s[i:i+3] for i in range(len(s)-2)}

def freeze():
    from transformers import AutoTokenizer
    from fresh_flower_names import english
    checked_dir(D,2*2**30,operation='冻结新俗名植物 Qwen 问题')
    src=read(MATERIAL/'conclusion.json');qpanel=read(MATERIAL/'panel.json');assert src['descriptive']
    assert read(MATERIAL/'closeout.json')['missing']==[] and file_sha(MATERIAL/'panel.json')==read(MATERIAL/'readback.json')['panel.json']
    tok=AutoTokenizer.from_pretrained(F.B.MODEL,local_files_only=True);all_names={r['taxon'] for v in qpanel.values() for r in v}
    donors=[r for r in read(MATERIAL/'species.json') if r['taxon'] not in all_names]
    def mode(li):return max(COLORS,key=lambda c:sum(x['color']==c for x in li))
    global_mode=mode(donors);grams_ref=[grams(r['name']) for r in donors];qs=[]
    for stage,li in qpanel.items():
        for r in li:
            gd=[v for v in donors if v['genus']==r['genus']];fd=[v for v in donors if v['family']==r['family']]
            for rank,name in [('primary',r['name']),('alias',r['secondary'])]:
                if not name:continue
                g=grams(name)
                ni=min(range(len(donors)),key=lambda i:(-len(g&grams_ref[i])/len(g|grams_ref[i]),donors[i]['taxon']))
                for fr in (0,1):
                    fid=fr+(2 if stage=='confirm' else 0)
                    prompt=FRAMES[fid].format(name=name)+'\nAnswer with one lowercase English basic colour word only, without punctuation.'
                    assert not set(english(prompt).split())&set(COLORS+['grey'])
                    chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                    seq=tok(chat,add_special_tokens=False,return_offsets_mapping=True);start=chat.index(name,chat.index(prompt));end=start+len(name)
                    span=[k for k,(a,b) in enumerate(seq.offset_mapping) if a<end and b>start];assert span and span[-1]+1<len(seq.input_ids)-1
                    qs.append(dict(case_id=f"{stage}/{r['usda']}/{rank}/{fr}",family_id=r['family'],cohort=stage,stage=stage,frame=fr,frame_id=fid,form=rank,noun=name,part='flower',taxon=r['taxon'],family=r['family'],genus=r['genus'],previous_family=r['previous_family'],peer=r['peer'],refs=r['refs'],
                        color=r['color'],expected=r['color'],source='species name only',position='last prompt token',card=None,prompt=prompt,actual_input=chat,input_ids=list(seq.input_ids),entity_tokens=span,landmarks=[span[-1],span[-1]+1,len(seq.input_ids)-1],
                        baselines=dict(global_mode=global_mode,family=mode(fd) if fd else global_mode,genus=mode(gd or fd) if gd or fd else global_mode,spelling=donors[ni]['color']),genus_backoff='genus' if gd else 'family' if fd else 'global',spelling_donor=donors[ni]['taxon']))
    qs.sort(key=lambda q:(q['stage']!='discovery',q['case_id']));assert len(set(q['case_id'] for q in qs))==len(qs)
    write_lines(D/'questions.jsonl',qs);h=file_sha(D/'questions.jsonl')
    parent_path=ROOT/'tests/gpt5/result/routine-work/run-mzf6gss6/protocol.json';orig=read(parent_path);old=orig['analysis']['selection']
    v=versions();width=16*((max(len(q['input_ids']) for q in qs)+F.S.CAP+15)//16)
    cfg=dict(rules=RULE,versions=v,width=width,batch=8,choices=old['choices'],units=old['units'],material_sha=file_sha(MATERIAL/'panel.json'),identities=file_sha(MATERIAL/'species.json'),parent=src['run'],capacity=src['pair_capacity'])
    p=orig|dict(title='只给新英文物名：同属异色花与同种异名的自由选词及原生位置轨迹',objective='同属的两个不同物种能否分别选对花色？换同种的另一个英文俗名，正确率是否保持？',principle=RULE['sample'],hypothesis=RULE['gate'],criteria=RULE['gate'],alternatives=RULE['score'],family_ids=['real-object-color','unaided-part-color','fresh-flower-common-name'],entrypoint_sha256=file_sha(ENTRY),
        dataset=orig['dataset']|dict(id='fresh-flower-national-and-other-vernaculars',case_count=len(qs),content_sha256=h,questions_file_sha256=h,split_manifest_sha256=cfg['material_sha'],exposure=RULE['sample']),
        acquisition=orig['acquisition']|dict(entrypoint_sha256=file_sha(ENTRY),questions_file_sha256=h,code_sha256=digest(v),inputs_sha256=digest([q['input_ids'] for q in qs]),environment_sha256=digest(runtime_identity()),generation=dict(script_args=['collect'],max_new_tokens=F.S.CAP,thinking=False,greedy=True,width=width,batch=8),capture=dict(layers=list(range(40)),readouts=['last name token','immediate suffix','answer position'],boundary=RULE['native'])),
        analysis=orig['analysis']|dict(method_version='qwen-fresh-common-flower-contrast.v1',code_sha256=digest(v),scoring_sha256=digest(RULE),selection=cfg))
    validate_plan(p);save(D/'plan.json',p);print(len(qs),Counter(q['stage'] for q in qs),width,flush=True)

def evaluate(rs):
    result={}
    for fr in (0,1):
        group=[r for r in rs if r['frame']==fr];official={r['taxon']:r for r in group if r['form']=='primary'}
        pairs=[(r,official[r['peer']]) for n,r in official.items() if r['peer'] and n<r['peer']]
        simple=['global_mode','family','genus','spelling'];gains=[];lengths=[]
        for a,b in pairs:
            own=a['correct']+b['correct']
            controls=[(a['baselines'][k]==a['expected'])+(b['baselines'][k]==b['expected']) for k in simple]
            controls.append((a['word']==b['expected'])+(b['word']==a['expected']));gains.append([(own-v)/2 for v in controls])
            lengths.append(a['landmarks']==b['landmarks'] and len(a['entity_tokens'])==len(b['entity_tokens']))
        x=np.asarray(gains);n=len(pairs);bounds=None;means=None
        if n:
            rng=np.random.default_rng(31722026);bounds=np.quantile(x[rng.integers(0,n,(10000,n))].mean(1),.01,axis=0).tolist();means=x.mean(0).tolist()
        singles=list(official.values());fmt=sum(r['word'] in COLORS for r in singles);correct=sum(r['correct'] for r in singles)
        both=sum(a['correct'] and b['correct'] for a,b in pairs);aliases=[r for r in group if r['form']=='alias']
        fm={r['family_id'] for r in aliases};a_both=sum(r['correct'] and official[r['taxon']]['correct'] for r in aliases)
        result[fr]=dict(primary=len(singles),correct=correct,formatted=fmt,sibling_pairs=n,both=both,families=len(set(a['family_id'] for a,b in pairs)),both_exact_positions=sum(lengths),control_order=simple+['other_species_output'],gain=means,lower99=bounds,
            alias_n=len(aliases),alias_families=len(fm),alias_both=a_both,alias_same=sum(r['word'] in COLORS and r['word']==official[r['taxon']]['word'] for r in aliases),alias_passed=len(fm)>=12 and bool(aliases) and a_both>=.6*len(aliases),
            passed=n>=12 and n==len({a['family_id'] for a,b in pairs}) and fmt>=.9*len(singles) and correct>=.7*len(singles) and both>=.6*n and min(means)>.10 and min(bounds)>0)
    return result

def collect():
    import torch
    from safetensors import safe_open
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),2*2**30,operation='新物名真实自主选色的原生残差')
    p=read(qp.parent/'protocol.json');s=p['analysis']['selection'];qs=rows(qp);qm={r['case_id']:r for r in qs}
    assert file_sha(qp)==p['dataset']['content_sha256'] and versions()==s['versions'] and file_sha(MATERIAL/'panel.json')==s['material_sha'] and digest(p)==read(qp.parent/'preflight.json')['plan_sha256']
    rep=dict(run=read(qp.parent/'review.json')['server_run_id'],state='running',gates={},prepared=len(qs));rr=[];arts={'sources.zip':'reproducibility'}
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for f in s['versions']:z.write(ROOT/f,f)
        for n in ('panel.json','conclusion.json','closeout.json','history.json'):z.write(MATERIAL/n,'references/'+n)
    def flush():
        write_lines(w/'case_results.jsonl',rr);save(w/'conclusion.json',rep|dict(measured=sum('output' in r for r in rr)))
        save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=role,retention='important') for n,role in arts.items()]))
    flush();print('Verifying frozen Qwen3-14B snapshot',flush=True);F.P.checked_model_snapshot()
    native_forward=F.S.forward
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode(),patch.object(F.S,'BATCH',8),patch.object(F.S,'WIDTH',s['width']):
        m=Engine()
        try:
            for stage in ('discovery','confirm'):
                if stage=='confirm' and (not s['capacity'] or not all(r['passed'] for r in rep['gates']['discovery'].values())):break
                batch=[q for q in qs if q['stage']==stage];fields={};oldblock=m.block
                def forward(model,active,generated,first):
                    if not first:return native_forward(model,active,generated,False)
                    n=len(active);full=np.empty((n,41,3,5120),dtype=np.uint16)
                    @contextmanager
                    def block(b):
                        with oldblock(b) as layer:
                            cursor=0;handles=[];kept=None
                            def coords(x):
                                batch=active[cursor:cursor+8];idx=[[s['width']-len(q['input_ids'])+i for i in q['landmarks']] for q in batch]
                                return x[torch.arange(len(batch),device=x.device)[:,None],torch.tensor(idx,device=x.device)]
                            def transfer(tensor):return tensor.contiguous().view(torch.uint16).cpu().numpy()
                            def before(_,args):
                                nonlocal cursor
                                v=coords(args[0]);full[cursor:cursor+len(v),b]=transfer(v)
                                if b<39:cursor+=len(v)
                            def post(_,args):
                                nonlocal kept
                                kept=coords(args[0])
                            def finish(_,args,value):
                                nonlocal cursor
                                v=kept+coords(value);full[cursor:cursor+len(v),40]=transfer(v);cursor+=len(v)
                            handles.append(layer.input_layernorm.register_forward_pre_hook(before))
                            if b==39:handles.extend([layer.post_attention_layernorm.register_forward_pre_hook(post),layer.mlp.down_proj.register_forward_hook(finish)])
                            try:yield layer
                            finally:
                                for h in handles:h.remove()
                            assert cursor==n
                    with patch.object(model,'block',block):chunks=native_forward(model,active,generated,True)
                    final=np.concatenate([c['y'][:len(c['rows'])].contiguous().view(torch.uint16).numpy() for c in chunks])
                    assert np.array_equal(full[:,40,2],final)
                    fields['hs']=full;return chunks
                with patch.object(F.S,'forward',forward):native,out,fname=F.S.strict_generate(m,batch,s,w)
                del native
                path=stage+'-positions.npz';np.savez_compressed(w/path,ids=[q['case_id'] for q in batch],hs=fields['hs'],positions=[q['landmarks'] for q in batch],token_ids=[[q['input_ids'][i] for i in q['landmarks']] for q in batch])
                arts[path]=arts[fname]='native_field'
                for r in out:
                    q=qm[r['case_id']];r.update({k:q[k] for k in ('taxon','family','genus','form','refs','peer','previous_family','entity_tokens','landmarks','baselines','genus_backoff')})
                    word=r['output'].strip().casefold() if r['eos'] else None;r['word']='gray' if word=='grey' else word
                    assert r['correct']==(r['word']==q['expected'])
                    r['full_field']=fname;r['position_field']=path
                rr+=out;rep['gates'][stage]=evaluate(out);flush()
        finally:m.close()
    measured={r['case_id'] for r in rr}
    for q in qs:
        if q['case_id'] not in measured:rr.append({k:q[k] for k in ('case_id','family_id','noun','part','stage','frame','taxon','form','expected')}|dict(missing='保留组同属异色科数不足或发现行为门未过，没有执行模型前向。'))
    rep['state']='completed';rep['unopened']=len(qs)-len(measured);flush()

if __name__=='__main__':(freeze if sys.argv[1]=='freeze' else collect)()
