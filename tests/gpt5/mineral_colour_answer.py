"""Greedy full answers to documented mineral body colours, with matched prompt-form controls."""
from collections import Counter,defaultdict
from functools import partial
import os,re,sys,time
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').exists())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import real_object_color_atlas as B
import object_color_form_transfer as F
import mineral_colour_answer_material as M
from real_object_color_material import COLORS,write_lines
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan
from deploy.test_archive_client import save,runtime_identity
from deploy.storage_policy import checked_dir
from long_color_binding import progress,checked_model_snapshot

OUT=M.OUT;ENTRY=ROOT/'tests/gpt5/mineral_colour_answer.py';VIEW=ROOT/'tests/gpt5/mineral_colour_answer_view.py'
METHOD=M.METHOD;BATCH=12
CAP={'original':48,'form':16}
OTHER='silver golden gold metallic beige teal turquoise violet cream amber olive cyan maroon bronze copper'.split()
WORDS=sorted(set(COLORS+['grey']+OTHER))
HUE=re.compile(r'\b('+'|'.join(WORDS)+r')\b',re.I)
NEG=re.compile(r"\b(not|never|no|neither|nor|except|however|but|unlike|instead|actually|rather|correction|correct myself|depends|variable|unknown|varies|maybe|possibly|could|might|question|choose|which)\b",re.I)
FRAMES=['A museum records the normal, visible exterior of each specimen under white light. The record concerns an ordinary {object}. Which basic color fits the visible surface? Use what one would see with the naked eye.',
        'Complete a specimen label for an ordinary {object}, seen in daylight. Report its typical visible body color. Ignore the color of a powder, polished section or transmitted light.']
EXTRAS={'cherepanovite':'pale gray; different reflected-light field','palarstanide':'steel gray; different reflected-light field','neyite':'lead gray on fresh material; later tarnish','aguilarite':'lead gray explicitly on the fresh surface','lengenbachite':'steel gray before tarnish','argyrodite':'steel gray with a minor red tint before tarnish','pautovite':'dark steel gray, separately described in reflected light','liveingite':'lead gray with internal reflections'}
RULES=dict(population='All 53 exposed species, both exact prior plaintext prompts and two new chat forms. Same two forms on 8 green/8 gray familiar photo controls previously measured, plus no-name mineral controls. Controls were selected for prior naming, not independent generalization. Hold out new mineral names AND recorded RRUFF structural groups against previous materials; source pool fixed without model outputs, one-sided hand-sample macro hue mandatory. 450 primary-source candidates, only exact accepted identity; independently read candidate macro clauses after source hash check. Supplemental gray enrichment for fresh/tarnish or reflected-light distinction. Public taxa and model pretraining exposure unknown.',
  sequence='Greedy BF16 fixed size. Archived step 1 and matching exact prompts reused for original. Plain continuation up to 48 tokens, chat (thinking disabled) up to 16; stop on native EOS, retain every token. A complete first sentence with explicit punctuation is also evaluated separately for plain continuations even when the whole text is length-censored. Never call a censored fragment a complete response.',
  score='Strict form requires natural EOS and exactly one lowercase alphabetic English token-string equal to the reference basic colour, grey=gray only. First lexical hue records first recognized basic or extended word including silver whether or not it answers the question. Conservative final score only for EOS, single unambiguous affirmative hue and acceptable answer shape. Uncertainty, competing colours, questions, alternatives, negations, self-correction, out-of-scope descriptive contexts and missing EOS kept distinct. Raw first-sentence score is separate, based on grammar of the answer-bearing clause. Full text retained for inspection. Strict, final and first scores never substituted to pass a gate.',
  gate='Open reserved diagnostic examples only if forms on calibration minerals produce >=90% completed one-word lowercase answers within each color/frame, and familiar controls yield >=6/8 strict hits per color/frame. Unopened cases kept with reasons. Confirmatory identity accuracy on held objects requires each colour/wording >=12 species, >=8 independent structural groups and >=75% strict hits; report smaller diagnostic panels with no mechanism upgrade. Across both wordings require better balanced held reference accuracy than name-blind and training-only character trigrams. Never perform edits on a failed gate. This run measures behavior; new causal acquisition requires a separate freeze even if eligible.',
  fields='Save full B39 G/U/A and post/y at original last prompt position. Save native BF16 G/U/A for all 52 previously frozen candidates at EVERY predicted token, including EOS. Record token IDs, explicit generation step and readout position. These are observations; upstream and interventions absent.')
def versions():
    return F.versions()|{p.relative_to(ROOT).as_posix():file_sha(p) for p in (ENTRY,VIEW,ROOT/'tests/gpt5/mineral_colour_answer_material.py')}
def normal(w):return 'gray' if w=='grey' else w.lower()
def classify(text,ended,mode):
    words=[normal(m[0].lower()) for m in HUE.finditer(text)]
    field=bool(ended and re.fullmatch('[a-z]+',text))
    sentence=re.search(r'^\s*(.*?[.!?](?=\s|$)|.*?[.!?]["”\'](?=\s|$))',text,re.S)
    def read_answer(s):
        hues=[normal(m[0].lower()) for m in HUE.finditer(s)];unique=set(hues)
        if not hues:return None,'no recognized colour'
        if NEG.search(s) or '?' in s:return None,'qualified/negated/corrected'
        if len(unique)>1:return None,'multiple competing colours'
        if re.search(r'\b(streak|powder|polished|transmitted|ink|paper|light source|alternative|choices|options)\b',s,re.I):return None,'different referent or offered alternatives'
        word=hues[0];pattern='(?:gr[ae]y)' if word=='gray' else re.escape(word)
        # Limit inference to an affirmative answer close to the beginning of the clause.
        head=r"""^[\s"'“”‘’*:\-]*(?:(?:down|that|the word|the colou?r|a|an|the|is|typically|usually|mostly|predominantly|generally|pale|dark|deep|bright|light|dull|steel|lead|shade of|shades of|single word|a shade of|its surface is|it is|it's|in the field|as|appears|to be)\b[\s"'“”‘’:,*\-]*){0,12}"""
        if not re.search(head+pattern+r'\b',s.strip(),re.I):return None,'ambiguous answer syntax'
        if mode=='form' and not re.fullmatch(r'\s*(?:'+pattern+r')[.!]?\s*',s,re.I):return None,'form contains extra text'
        return word,'one affirmative colour'
    final,why=read_answer(text) if ended else (None,'budget exhausted')
    clause,reason=read_answer(sentence[0]) if sentence else (None,'no complete sentence')
    return dict(format_ok=field,first_hue=words[0] if words else None,hues=words,final_hue=final,final_reason=why,
        sentence_hue=clause,sentence_reason=reason,sentence=sentence[0] if sentence else None,multiple=len(set(words))>1,
        silver='silver' in words,qualifier=bool(NEG.search(text)),strict_word=normal(text) if field else None)

def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,3*2**30,operation='冻结矿物完整答色')
    par=B.read(M.BASE/'closeout.json');src=Path(par['work']);parents=B.rows(src/'questions.jsonl');rr={r['case_id']:r for r in B.rows(src/'case_results.jsonl')}
    first={q['noun']:q for q in parents if q['stage']=='mineral' and q['frame']==0}
    refs=B.read(OUT/'references.json')['items'];hold={}
    for v in refs:
        n=v['name'];color=(v.get('hues') or [None])[0]
        if n in EXTRAS:color='gray'
        if color in ('green','gray') and v.get('sha256'):
            hold[n]=dict(noun=n,family=v['group'],expected=color,source_url=v['source'],sha256=v['sha256'],reason=EXTRAS.get(n,'one basic macroscopic hue'))
    assert not (set(hold)&set(first)) and not ({v['family'] for v in hold.values()}&{q['family'] for q in first.values()})
    assert set(EXTRAS)<=set(hold)
    tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True)
    cases=[]
    def add(n,fam,col,source,stage,mode,frame,prompt,old=None):
        actual=prompt if mode=='original' else tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        ids=tok.encode(actual,add_special_tokens=False)
        if old:assert ids==old['input_ids']
        assert len(ids)+CAP[mode]<=176
        cases.append(dict(case_id=f'{stage}-{n}-{mode}-{frame}',noun=n,family_id=fam,cohort=stage,mode=mode,frame=frame,expected=col,source=source,prompt=prompt,actual_input=actual,input_ids=ids,source_case=old['case_id'] if old else None))
    def forms(n,fam,col,src,stage,obj):
        for f,frame in enumerate(FRAMES):add(n,fam,col,src,stage,'form',f,frame.format(object=obj)+'\n'+F.FORMAT)
    for q in parents:
        if q['stage']=='mineral':add(q['noun'],q['family'],q['expected'],q['source_url'],'discovery','original',q['frame'],q['prompt'],q)
    for n,q in first.items():forms(n,q['family'],q['expected'],q['source_url'],'discovery','unweathered hand specimen of '+n)
    controls={'green':('grass','moss','basil','lettuce','ivy','parsley','hedge','lawn'),'gray':('cement','concrete','gravel','pavement','road','roadway','sidewalk','tarmac')}
    for color,names in controls.items():
        for n in names:
            q=next(q for q in parents if q['stage']=='historical' and q['noun']==n)
            assert q['expected']==color
            forms(n,q['family'],color,'Visual Genome / '+q['family'],'familiar',n)
    forms('unnamed mineral','no identity',None,'no specific reference','blank','unweathered hand specimen of an unspecified mineral')
    for n,v in sorted(hold.items()):forms(n,v['family'],v['expected'],v['source_url'],'independent','unweathered hand specimen of '+n)
    save(OUT/'held-panel.json',hold);qp=OUT/'questions.jsonl';write_lines(qp,cases);sha=file_sha(qp);code=versions()
    s=RULES|dict(versions=code,batch=BATCH,caps=CAP,parent=par['run'],choices=B.read(src/'protocol.json')['analysis']['selection']['choices'],units=B.read(M.BASE/'archived-group-members.json')['group_ids'],
       hashes={p.name:file_sha(p) for p in (OUT/'history.json',OUT/'references.json',OUT/'reference-pool.json',OUT/'held-panel.json')},
       old_hashes={n:file_sha(src/n) for n in ('questions.jsonl','case_results.jsonl','mineral-native.npz')})
    p0=B.read(src/'protocol.json');p=p0|dict(title='矿物名称与体色：旧续写的完整生成、单词表单和独立结构组',objective='原先先写 down 或冠词的回答接下来是否出现有据的颜色；进入明确填写格式后能否根据未见矿种选色？',
       principle=RULES['sequence'],hypothesis='新表单能控制首词格式，独立矿物身份能比无名与字形基线更好地预测手标本的参照颜色。',alternatives='惯用短语、色词基率、稀有名词、材料描述或词义粒度造成先前结果。',criteria=RULES['gate'],
       dataset=p0['dataset']|dict(id='mineral-name-to-full-colour',case_count=len(cases),content_sha256=sha,questions_file_sha256=sha,exposure=RULES['population'],split_manifest_sha256=digest([(q['case_id'],q['family_id']) for q in cases])),
       acquisition=p0['acquisition']|dict(inputs_sha256=digest([q['input_ids'] for q in cases]),questions_file_sha256=sha,code_sha256=digest(code),entrypoint_sha256=file_sha(ENTRY),environment_sha256=digest(runtime_identity()),
          generation=dict(script_args=['collect'],greedy=True,cap_by_mode=CAP,batch=BATCH,no_thinking_for_forms=True),capture=dict(layers=[39],targets=['B39/U'+str(i) for u in s['units'].values() for i in u],readouts=['last prompt token','every generated prediction position'],boundary=RULES['fields'])),
       analysis=dict(method_version=METHOD,selection=s,scoring_sha256=digest(RULES),code_sha256=digest(code),required_artifact_roles=['questions','results','case_results','native_field']),entrypoint_sha256=file_sha(ENTRY))
    validate_plan(p)
    if (OUT/'plan.json').exists():assert digest(p)==digest(B.read(OUT/'plan.json'))
    save(OUT/'plan.json',p);print(len(cases),Counter(v['expected'] for v in hold.values()),digest(p))

def summarize(rows):
    panels={}
    for r in rows:
        k='/'.join((r['cohort'],r['mode'],r['expected'] or 'unspecified',str(r['frame'])))
        if r.get('missing'):continue
        z=panels.setdefault(k,Counter());z['n']+=1
        for key in ('eos','format_ok','strict','first_hit','final_hit','sentence_hit','multiple','silver','qualifier','contains_target','first_token_hit'):z[key]+=int(r[key])
        z['sentence_complete']+=r['sentence'] is not None;z['first_hue_present']+=r['first_hue'] is not None
    return {k:dict(v) for k,v in panels.items()}

def collect():
    import torch
    from safetensors import safe_open
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    from mineral_colour_answer_view import build
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);p=B.read(qp.parent/'protocol.json');rid=B.read(qp.parent/'review.json')['server_run_id'];qs=B.rows(qp);s=p['analysis']['selection']
    w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),3*2**30,operation='矿物完整回答实测');src=Path(B.read(M.BASE/'closeout.json')['work'])
    assert rid and digest(p)==B.read(qp.parent/'preflight.json')['plan_sha256'] and s['versions']==versions() and file_sha(qp)==p['dataset']['content_sha256']
    for n,h in s['old_hashes'].items():assert file_sha(src/n)==h
    with ZipFile(w/'sources-and-references.zip','w',ZIP_DEFLATED) as z:
        for n in versions():z.write(ROOT/n,n)
        for n,h in s['hashes'].items():assert file_sha(OUT/n)==h;z.write(OUT/n,n)
        z.write(M.BASE/'minerals/rruff-2019.csv','rruff-2019.csv')
    units=sorted(set(sum(s['units'].values(),[])));arts={'sources-and-references.zip':'evidence'};records={};rep=dict(run_id=rid,state='running')
    def flush():
        write_lines(w/'case_results.jsonl',records.values());save(w/'conclusion.json',rep)
        save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in arts.items()]))
    flush();checked_model_snapshot()
    prev={r['case_id']:r for r in B.rows(src/'case_results.jsonl')};start=time.monotonic()
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode():
        m=Engine();t=m.t;eos=m.model.generation_config.eos_token_id;eos={eos} if isinstance(eos,int) else set(eos)
        def phase(batch,label):
            gens=[[] for _ in batch];trace=np.zeros((len(batch),max(CAP.values()),len(units),3),np.uint16)
            native={k:np.zeros((len(batch),d),np.uint16) for k,d in [('g',17408),('u',17408),('a',17408),('post',5120),('y',5120)]}
            accepted=set()
            with np.load(src/'mineral-native.npz') as original:
                idx={str(n):i for i,n in enumerate(original['ids'])}
                for i,q in enumerate(batch):
                    if q['mode']!='original':continue
                    parent=q['source_case'];j=idx[parent];first=prev[parent]['top'];gens[i].append(first)
                    for k in native:native[k][i]=original[k][j]
                    trace[i,0]=np.stack([native[k][i,units] for k in ('g','u','a')],axis=-1)
                    if first in eos:accepted.add(i)
            for step in range(max(CAP[q['mode']] for q in batch)):
                active=[i for i,q in enumerate(batch) if i not in accepted and len(gens[i])==step and step<CAP[q['mode']]]
                if not active:continue
                chunks=[]
                for j in range(0,len(active),BATCH):
                    part=active[j:j+BATCH];seq=[batch[i]['input_ids']+gens[i] for i in part]
                    width=max(16,((max(map(len,seq))+15)//16)*16);seq+=([seq[-1]]*(BATCH-len(seq)))
                    ids=t.full((BATCH,width),m.tok.pad_token_id,dtype=t.long,device='cuda');valid=t.zeros_like(ids,dtype=t.bool)
                    for b,ss in enumerate(seq):ids[b,-len(ss):]=t.tensor(ss,device='cuda');valid[b,-len(ss):]=True
                    chunks.append(dict(part=part,x=m.decoder.embed_tokens(ids).cpu(),mask=valid[:,None,None,:]&t.ones(width,width,dtype=t.bool,device='cuda').tril(),pos=(valid.cumsum(-1)-1).masked_fill(~valid,0)))
                for b in range(40):
                    with m.block(b) as l:
                        for c in chunks:
                            x=c['x'].cuda();q,k,v=m.qkv(l,x,m.rope(x,c['pos']));z=m.attention(l,q,k,v,c['mask']).reshape_as(x)
                            if b<39:c['x']=m.residual(l,x,z).cpu();continue
                            post=x+l.self_attn.o_proj(z);h=l.post_attention_layernorm(post);g=l.mlp.gate_proj(h);u=l.mlp.up_proj(h);a=l.mlp.act_fn(g)*u;y=post+l.mlp.down_proj(a)
                            n=len(c['part']);picked=m.logits(y[:,-1]).argmax(-1).tolist()
                            def bits(v):return v.contiguous().cpu().view(t.uint16).numpy()
                            index=c['part'];trace[index,step]=np.stack([bits(v[:n,-1,units]) for v in (g,u,a)],axis=-1)
                            if step==0:
                                for k,v in [('g',g),('u',u),('a',a),('post',post),('y',y)]:native[k][index]=bits(v[:n,-1])
                            for i,token in zip(index,picked):gens[i].append(token);accepted.update([i] if token in eos else [])
                    if b in (0,19,39):progress(f'{label} step {step+1}, {len(active)} active',step*40+b+1,max(CAP[q['mode']] for q in batch)*40,start,m)
                del chunks
            for i,(q,ids) in enumerate(zip(batch,gens,strict=True)):
                ended=ids[-1] in eos;text=m.tok.decode(ids[:-1] if ended else ids,skip_special_tokens=False)
                d=classify(text,ended,q['mode']);target=q['expected'];first_token=m.tok.decode(ids[:1]);correct=d['strict_word']==target if target else False
                r={k:q[k] for k in ('case_id','family_id','cohort','noun','frame','mode','expected','source')}|d|dict(run_id=rid,input=q['prompt'],output=text,generated_ids=ids,eos=ended,first_token=first_token,first_token_hit=bool(target and normal(first_token.strip().lower())==target),strict=correct,
                    contains_target=bool(target and target in d['hues']),first_hit=bool(target and target==d['first_hue']),final_hit=bool(target and target==d['final_hue']),sentence_hit=bool(target and target==d['sentence_hue']),intervention=None)
                r['counterexample']=None if r['final_hit'] else r['final_reason'] if not r['final_hue'] else 'different source colour'
                records[q['case_id']]=r
            name=label+'-native.npz';np.savez_compressed(w/name,ids=[q['case_id'] for q in batch],units=units,trace=trace,lengths=np.array(list(map(len,gens))),**native);arts[name]='native_field'
            rep['panels']=summarize(list(records.values()));flush()
        try:
            phase([q for q in qs if q['cohort']!='independent' and q['mode']=='form'],'forms')
            pan=rep['panels'];checks={}
            for c in ('green','gray'):
                for f in (0,1):
                    obj=pan[f'familiar/form/{c}/{f}'];old=pan[f'discovery/form/{c}/{f}']
                    checks[f'{c}/{f}']=obj['n']==8 and obj['strict']>=6 and old['format_ok']>=.9*old['n']
            rep['opening']=checks;flush()
            if all(checks.values()):phase([q for q in qs if q['cohort']=='independent'],'independent')
            else:
                for q in qs:
                    if q['cohort']=='independent':records[q['case_id']]={k:q[k] for k in ('case_id','family_id','cohort','noun','frame','mode','expected','source')}|dict(run_id=rid,input=q['prompt'],missing='Discovery lowercase-field or familiar-colour calibration failed',intervention=None)
            phase([q for q in qs if q['mode']=='original'],'original')
        finally:m.close()
    confirmed={}
    for c in ('green','gray'):
        for f in (0,1):
            subset=[r for r in records.values() if r['cohort']=='independent' and r['expected']==c and r['frame']==f and not r.get('missing')]
            confirmed[f'{c}/{f}']=dict(n=len(subset),families=len({r['family_id'] for r in subset}),hits=sum(r['strict'] for r in subset),
                passed=len(subset)>=12 and len({r['family_id'] for r in subset})>=8 and sum(r['strict'] for r in subset)>=.75*len(subset))
    rep.update(confirmed=confirmed,baseline=baselines(qs,records),state='completed',measured=sum(not r.get('missing') for r in records.values()),prepared=len(qs))
    rep['eligible_for_new_causal_protocol']=all(v['passed'] for v in confirmed.values()) and rep['baseline']['beats_both']
    build(w,qs,list(records.values()),units);arts['mineral-3d.html']='derived';flush()

def baselines(qs,records):
    train={q['noun']:q['expected'] for q in qs if q['cohort']=='discovery'}
    def grams(x):s=' '+x+' ';return {s[i:i+3] for i in range(len(s)-2)}
    def guess(name):
        g=grams(name);similar=lambda k:len(g&grams(k))/max(1,len(g|grams(k)))
        n=min(train,key=lambda k:(-similar(k),k));return train[n]
    byframe={};wins=[]
    for f in (0,1):
        blank=next(r.get('strict_word') for r in records.values() if r['cohort']=='blank' and r['frame']==f)
        vals={}
        for c in ('green','gray'):
            group=[r for r in records.values() if r['cohort']=='independent' and r['expected']==c and r['frame']==f and not r.get('missing')]
            if group:vals[c]=dict(n=len(group),strict=sum(r['strict'] for r in group),blind=len(group)*int(blank==c),name=sum(guess(r['noun'])==c for r in group))
        if len(vals)==2:
            mean=lambda key:sum(v[key]/v['n'] for v in vals.values())/2
            wins.append(mean('strict')>max(.5,mean('blind'),mean('name')))
        byframe[str(f)]=dict(blank=blank,cells=vals)
    return dict(byframe=byframe,beats_both=len(wins)==2 and all(wins))
if __name__=='__main__':{'freeze':freeze,'collect':collect}[sys.argv[1]]()
