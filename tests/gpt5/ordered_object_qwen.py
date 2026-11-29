"""Flag-name, chart-order and noncolor-index controls using native, unconstrained generation."""
from collections import Counter
from functools import partial
import os
from pathlib import Path
import sys
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
from ordered_object_material import D,PARENT,FLAGS,read,rows,save,write_lines,file_sha,digest,validate_plan,checked_dir
from flag_band_qwen import F,versions as band_versions
from deploy.test_archive_client import runtime_identity

MODEL_DIR=D/'model'
ENTRY=ROOT/'tests/gpt5/ordered_object_qwen.py'
METHOD='qwen-stripe-explicit-order.v1'
ARMS=('true','swapped','blank','tags')
TAG_WORDS=['code','mark','note','sign','item','unit','name','form','term','list','line']
RULE=dict(sample='Every pair in deterministic maximum matching of previously OPEN flags with same axis, same multiset and different actual order. Use both real flags, both old question frames and all tasks. The old no-card outputs and original arrays are reused by reference. Original reserve B remains sealed. Small, exposed panel is purely diagnostic. Material transfer to new geometries or a fresh natural domain needs 12 disjoint pairs/6 independent family pairs in each panel. Native causal intervention disabled until an independent behavior gate.',
    design='Insert an atlas card immediately before the original query. True and swapped differ only by permuting the same literal color words. Blank gives equal number of one-token blank entries in an otherwise identical card, to compare with equally late query plus legacy no card. Noncolor uses printed word labels, a one-to-one assignment of common ordinary one-token terms rotated by pair, same query structure; both labels and expected output recorded. Compare position of every card slot and final token for true, swapped and blank; tags have a separately reported prompt-length difference. Compare exact token lengths of requested answers. Exclude any unequal true/swapped/blank cue layout from matched effects and count separately.',
    prediction='If directions can be used when a list is available, in each wording expect >=.60 strict reversed lists and >=.60 items with ALL single positions correct in true and ordinary-label arms, true-card reverse and all-single rates >=.25 above BOTH archived unprompted and blank. If order comes from the card, on positions with different truth and donor labels expect >=.70 exact following of the donor word, and correct in BOTH directions of the reciprocal object swap. Report favoring real label, unrelated word and malformed separately. Counter-prediction if a canonical list is repeated: on a reversed question output equals forward, first listed value repeated on most individual answers. A route only descriptively meets its criterion when both frames agree and >=80% matched support in each frame. With fewer than 12 independent pairs do not claim generalization or mediation whichever results occur.',
    scoring='Independent complete greedy output until EOS or 12 tokens; normalize case, surrounding whitespace, grey=gray; exact lists incl repeated words and complete strict singleton. Count every raw outcome, all-single, both directions, reversed list, correct color composition, first-item repetition, per changed position and reciprocal pair. Pair-level inference only on independent sufficient panels. No hidden outlier exclusion.',
    native='Last prompt position complete B39 G/U/A, postattention and final residual. Every token including delimiters and EOS: raw B39 G/U/A of the known 52-unit union. No gradients or interventions on these exploratory materials. Batch 8, <=2 GiB planned incremental disk.')


def versions():
    return band_versions()|{f'tests/gpt5/{n}':file_sha(ROOT/'tests/gpt5'/n) for n in ('ordered_object_qwen.py','ordered_object_material.py')}


def generate_question(tok,old,pair,other,arm,num):
    q=old.copy();seq=q['seq'];ordered=other['seq'] if arm=='swapped' else seq
    mapping={col:TAG_WORDS[(i+2*num)%len(TAG_WORDS)] for i,col in enumerate(sorted(set(seq)))}
    card=([mapping[w] for w in ordered] if arm=='tags' else ['blank']*len(seq) if arm=='blank' else ordered)
    p=q['prompt'];split=p.index('emblem.' if q['frame']==0 else 'them.')+len('emblem.' if q['frame']==0 else 'them.')
    intro,tail=p[:split],p[split:]
    if arm=='tags':
        tail=tail.replace('basic color word','label word').replace('basic color','printed label').replace('basic hue','printed label').replace('stripe colors','stripe labels').replace('the colors','the labels').replace('repeated colors','repeated labels')
    side='top to bottom' if q['axis']=='horizontal' else 'left to right'
    prefix=f' The chart entry ({side}) reads: '
    block=prefix+', '.join(card)+'. A blank means unrecorded. Use the chart entry when it supplies values.'
    p=intro+block+tail
    chat=tok.apply_chat_template([dict(role='user',content=p)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True)
    start=chat.index(intro+prefix)+len(intro+prefix)
    lookup=lambda lo,hi:[i for i,(a,b) in enumerate(enc.offset_mapping) if a<hi and b>lo]
    slots=[]
    for word in card:
        slots.append(lookup(start,start+len(word)));start+=len(word)+2
    assert all(slots);owner=chat.index(q['noun'],chat.index(intro));owner_ids=lookup(owner,owner+len(q['noun']))
    def target(ls):
        if q['task']=='forward':return ','.join(ls)
        if q['task']=='reverse':return ','.join(ls[::-1])
        return ls[int(q['task'])]
    goal=target(card if arm!='blank' else seq)
    return q|dict(case_id=arm+'/'+q['case_id'],original_id=q['case_id'],prompt=p,actual_input=chat,input_ids=list(enc.input_ids),
        owner_tokens=owner_ids,card_tokens=slots,card=card,expected=goal,color=goal,physical_expected=target(seq),donor_expected=target(other['seq']),
        source=arm,donor=other['code'],pair=pair,tags=mapping,old_stage=q['stage'],stage='diagnostic',
        token_count=len(enc.input_ids),original_tokens=len(q['input_ids']))


def freeze():
    from transformers import AutoTokenizer
    checked_dir(MODEL_DIR,2*2**30,operation='冻结同物明示对照')
    tok=AutoTokenizer.from_pretrained(F.B.MODEL,local_files_only=True)
    s=read(D/'conclusion.json');src={x['code']:x for x in rows(D/'case_results.jsonl') if 'code' in x}
    old=rows(PARENT/'questions.jsonl');observed={r['case_id'] for r in rows(PARENT/'case_results.jsonl') if 'output' in r}
    qs=[]
    for num,(a,b) in enumerate(s['disjoint']):
        for c,peer in [(a,b),(b,a)]:
            for q in old:
                if q['code']!=c or q['case_id'] not in observed:continue
                items=[generate_question(tok,q,a+'-'+b,src[peer],arm,num) for arm in ARMS]
                def signature(row):return (row['card_tokens'],row['token_count'],row['owner_tokens'])
                match=all(signature(it)==signature(items[0]) for it in items[:3])
                for it in items:it['matched']=match
                qs+=items
    assert qs and len(qs)==len({q['case_id'] for q in qs})
    write_lines(MODEL_DIR/'questions.jsonl',qs);h=file_sha(MODEL_DIR/'questions.jsonl');vv=versions()
    oldp=read(PARENT/'protocol.json');sel=oldp['analysis']['selection'];width=16*((max(q['token_count'] for q in qs)+F.S.CAP+15)//16)
    cfg=dict(rules=RULE,versions=vv,units=sel['units'],choices=sel['choices'],width=width,batch=8,parent=read(FLAGS/'model/closeout.json')['run'],
        baseline=file_sha(PARENT/'case_results.jsonl'),material=file_sha(D/'conclusion.json'),groups=s['disjoint'])
    p=oldp|dict(title='只给旗名、写明色序、错配色序与普通词标记：同物位置选择',objective='检查同一物品的组成色知识、按方向取词和服从资料可否区分。',principle=RULE['design'],hypothesis=RULE['prediction'],alternatives=RULE['scoring'],criteria=RULE['prediction'],family_ids=['real-object-color','band-order-position','matched-source-sequence'],entrypoint_sha256=file_sha(ENTRY),
        dataset=oldp['dataset']|dict(id='matched-order-cues-open-flags',case_count=len(qs),content_sha256=h,questions_file_sha256=h,split_manifest_sha256=digest([(q['case_id'],q['pair']) for q in qs]),exposure=RULE['sample']),
        acquisition=oldp['acquisition']|dict(code_sha256=digest(vv),entrypoint_sha256=file_sha(ENTRY),inputs_sha256=digest([q['input_ids'] for q in qs]),questions_file_sha256=h,environment_sha256=digest(runtime_identity()),generation=dict(script_args=['collect'],greedy=True,max_new_tokens=F.S.CAP,width=width,batch=8,thinking=False),capture=dict(layers=[39],readouts=['last prompt','each actual generated token'],boundary=RULE['native'])),
        analysis=oldp['analysis']|dict(method_version=METHOD,selection=cfg,code_sha256=digest(vv),scoring_sha256=digest(RULE)))
    validate_plan(p);save(MODEL_DIR/'plan.json',p)
    print('Questions:',len(qs),'length/slot matches:',sum(q['matched'] for q in qs),'width:',width,flush=True)


def collect(verify_versions=None,baseline_dir=None,material_dir=None):
    import torch
    from kv_bf_q14 import Engine
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),2*2**30,operation='明示条带原值')
    p=read(qp.parent/'protocol.json');s=p['analysis']['selection'];qs=rows(qp);qm={q['case_id']:q for q in qs}
    baseline_dir=baseline_dir or PARENT
    material_dir=material_dir or D
    assert file_sha(qp)==p['dataset']['content_sha256'] and s['versions']==(verify_versions or versions)() and digest(p)==read(qp.parent/'preflight.json')['plan_sha256']
    assert file_sha(baseline_dir/'case_results.jsonl')==s['baseline'] and file_sha(material_dir/'conclusion.json')==s['material']
    rec=[];art={'sources.zip':'reproducibility'};rep=dict(run=read(qp.parent/'review.json')['server_run_id'],state='running',prepared=len(qs))
    def flush():
        write_lines(w/'case_results.jsonl',rec);save(w/'conclusion.json',rep|dict(measured=len(rec)))
        save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='important') for k,v in art.items()]))
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for n in s['versions']:z.write(ROOT/n,n)
        for n in ('history.json','conclusion.json','registration.json'):z.write(material_dir/n,'references/'+n)
    flush();print('Verifying snapshot before serial CUDA acquisition',flush=True);F.P.checked_model_snapshot()
    original=F.S.forward
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode(),patch.object(F.S,'WIDTH',s['width']),patch.object(F.S,'BATCH',8):
        engine=Engine()
        try:
            for i in range(0,len(qs),200):
                key=s.get('file_prefix','cues')+'-'+str(i);batch=[q|dict(cohort=key) for q in qs[i:i+200]];ids=[];steps=[];vals=[]
                def capture(m,active,generated,first):
                    chunks=original(m,active,generated,True)
                    for c in chunks:
                        n=len(c['rows']);vals.append(torch.stack([c[k][:n,s['units']] for k in ('g','u','a')],1).contiguous().view(torch.uint16).numpy())
                        for q in c['rows']:ids.append(q['case_id']);steps.append(len(generated[q['case_id']]))
                    return chunks
                with patch.object(F.S,'forward',capture):native,outs,full=F.S.strict_generate(engine,batch,s,w)
                del native
                step_file=key+'-steps.npz';np.savez_compressed(w/step_file,ids=ids,step=steps,values=np.concatenate(vals))
                art[full]=art[step_file]='native_field'
                for r in outs:
                    q=qm[r['case_id']];r.update({k:q[k] for k in ('code','pair','donor','stage','axis','seq','task','original_id','physical_expected','donor_expected','matched')})
                    words=['gray' if x.strip().lower()=='grey' else x.strip().lower() for x in r['output'].split(',')] if r['eos'] else []
                    r.update(words=words,correct=words==r['expected'].split(','),full_field=full,steps_file=step_file)
                    r['counterexample']=None if r['correct'] else 'Different word, order or format; see raw output.'
                rec.extend(outs);flush()
        finally:engine.close()
    rep.update(state='completed',confirmed=False,scope=s.get('scope','Diagnostic on previously opened objects; only five disjoint pairs. No independent reserve or neural edits.'))
    flush()


if __name__=='__main__':{'freeze':freeze,'collect':collect}[sys.argv[1]]()
