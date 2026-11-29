"""Cross the real-flag context and the vocabulary of an explicitly written table."""
from collections import Counter
from pathlib import Path
import sys

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import ordered_object_qwen as base
from ordered_object_material import D as MATERIAL,FLAGS
from flag_band_sources import rows,read,write_lines,file_sha,digest,save,checked_dir,validate_plan,COLORS
from deploy.test_archive_client import runtime_identity

D=FLAGS.parent/'entry_context_v1'
PARENT=ROOT/read(MATERIAL/'model/closeout.json')['work']
ENTRY=ROOT/'tests/gpt5/entry_context_qwen.py'
METHOD='qwen-entry-context-vocab.v1'
TASKS=dict(forward='copy',reverse='reverse',**{'0':'first','1':'middle','2':'last'})
RULE=dict(sample='One lexicographically first flag per disjoint pair in the published five-pair calibration. Both historical frames for the same five identities. Only previously measured names, no access to the original reserve. Product is a diagnostic for reading a table; flag names identify actual items. The reversed table and ordinary words are assigned entries and never physical colors.',
    design='2 contextual headers (actual flag of NAME or ordinary record), 2 vocabularies (same three actual colors or the same archived ordinary words), 2 true/fully reversed printed orders, 2 new phrasings, 5 one-token readouts. Only header, entries and final key vary within a wording. Same instruction and output format in all cells. Header never asks about attributes. No forbidden color/flag cues in the neutral ordinary-word prompt. Match actual length, each entry token coordinate, each final query-key coordinate, and the response boundary across all 40 cells per object/wording. Match using tokenizer only before running. Use exact same 3 values per vocabulary under both contexts; no repeating values. No fallback to shorter unmatched panels.',
    prediction='Hypothesis: with a literal entry question the printed noncolor values can be copied and indexed even with the flag header. Calibration metric: within each object/wording and each of 4 cells require exact complete forward copy for BOTH presented orders. At least 4/5 per cell in both wordings for measurement. Next require per cell >=4/5 objects with both complete reverse answers and >=4/5 with all three singles correct on both orders. Compare ordinary-word vs color gaps within each header and the flag-by-vocabulary interaction on name-balanced hit rates. Flag-specific color bias prediction: on ordinary entries wrong full outputs composed of only basic colors increase by >=.25 with flag header versus neutral in both wordings; lack of such an increase and >=.8 correct in flag ordinary entries favors instruction-sensitive readout. Original flag framing and old instructions changed together; historical difference is descriptive. Report all answers even when calibration fails, do not promote downstream gates then.',
    scope='Five previously exposed names, five disjoint pairs, repeated wordings/rows; no independent candidate confirmation, no neural intervention. With five units even five same-signed independent effects give two-sided sign p=.0625, remaining geometry dependence weakens extrapolation. Native 52 B39 units at each emitted token and full B39 G/U/A at the first readout.')


def versions():
    return base.versions()|{ENTRY.relative_to(ROOT).as_posix():file_sha(ENTRY)}


def template(title,row,task,fr):
    if fr==0:
        return (f'This register concerns {title}. Its row has three written entries, from first to last: '
            +', '.join(row)+'.\nUse only the entries in that row. For copy, give all three from first to last. For reverse, give them from last to first. For first, middle, or last, give only that entry. Separate multiple words with commas. Use lowercase and no other text.\nRequest: '+TASKS[task]+'.')
    return (f'The subject of this register is {title}. The three entries, in reading order, are: '
        +', '.join(row)+'.\nTranscribe the requested entries exactly. The key copy reads the row in its written order; reverse reads it backwards. The keys first, middle, and last each select one entry. Reply in lowercase, with commas between words and nothing else.\nKey: '+TASKS[task]+'.')


def encode(tok,title,row,task,fr):
    prompt=template(title,row,task,fr)
    chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True)
    def span(lo,hi):return [i for i,(a,b) in enumerate(enc.offset_mapping) if a<hi and lo<b]
    start=chat.index(', '.join(row),chat.index(prompt));slots=[]
    for word in row:slots.append(span(start,start+len(word)));start+=len(word)+2
    request=chat.index(prompt)+len(prompt)-1-len(TASKS[task])
    return dict(prompt=prompt,actual_input=chat,input_ids=list(enc.input_ids),slots=slots,key_tokens=span(request,request+len(TASKS[task])))


def freeze():
    from transformers import AutoTokenizer
    checked_dir(D,2*2**30,operation='冻结登记表因子与逐词测量')
    hist=read(D/'history.json');assert hist['hits'][0]['total']==0
    previous=hist['parents']['calibration']
    for n in ('questions.jsonl','case_results.jsonl','protocol.json'):assert file_sha(PARENT/n)==previous['artifacts'][n]
    qmap={(r['code'],r['source'],r['frame'],r['task']):r for r in rows(PARENT/'questions.jsonl')}
    pairs=read(MATERIAL/'conclusion.json')['disjoint'];tok=AutoTokenizer.from_pretrained(base.F.B.MODEL,local_files_only=True)
    qs=[];titles={};wordcount=Counter()
    for i,(c,other) in enumerate(pairs):
        first=qmap[c,'true',0,'forward'];name=first['noun'];flag='the flag of '+name
        records=['the folder for '+word for word in ('filing','shipping','accounting','packaging','storage','cataloguing','catalogs','collection management')]
        records += ['the '+s+' folder for '+end for s in ('local','new','daily','archived','regional','central') for end in ('filing','internal accounting','incoming entries','the spring inventory','the spring inventory review','the annual inventory review records','the quarterly inventory review records')]
        records += ['the '+adj+' file'+where+when for adj in ('local','office','main','storage','daily') for where in ('',' on the desk',' at the end of the hall',' in the cabinet next to the desk') for when in ('',' for this week',' for the first week of the month')]
        records += ['the office folder kept on the top shelf of the cabinet beside the desk',
                    'the file for the weekly review of all incoming forms in the main office',
                    'the folder containing the office records for the first full week of the month']
        records=[t for t in records if t not in titles.values()]
        seq=first['seq'];tag=qmap[c,'tags',0,'forward']['card'];assert len(set(seq))==len(set(tag))==3
        def sig(e):return (len(e['input_ids']),e['slots'],e['key_tokens'])
        target=[sig(encode(tok,flag,seq,'forward',fr)) for fr in (0,1)]
        neutral=next(t for t in records if all(sig(encode(tok,t,seq,'forward',fr))==target[fr] for fr in (0,1)));titles[c]=neutral
        for fr in (0,1):
            signatures=[]
            for ctx,title in [('flag',flag),('neutral',neutral)]:
                for vocab,values in [('colour',seq),('ordinary',tag)]:
                    for order,card in [('listed',values),('flipped',values[::-1])]:
                        for task in TASKS:
                            enc=encode(tok,title,card,task,fr);signatures.append(sig(enc))
                            if ctx=='neutral' and vocab=='ordinary':
                                assert not any(w in enc['prompt'].lower().replace(',',' ').replace('.',' ').split() for w in COLORS+['colour','color','flag']) and name.lower() not in enc['prompt'].lower()
                            old=qmap[c,'true' if vocab=='colour' else 'tags',fr,task]
                            goal=card if task=='forward' else card[::-1] if task=='reverse' else [card[int(task)]]
                            physical=seq if task=='forward' else seq[::-1] if task=='reverse' else [seq[int(task)]]
                            source='/'.join((ctx,vocab,order))
                            qs.append(old|enc|dict(case_id='/'.join((c,str(fr),source,task)),context=ctx,vocabulary=vocab,order=order,card=card,
                                original_id=old['case_id'],source=source,expected=','.join(goal),color=','.join(goal),physical_expected=','.join(physical),
                                donor_expected=None,matched=True,owner_tokens=[],card_tokens=enc['slots'],token_count=len(enc['input_ids']),
                                stage='diagnostic',title=title,donor=None))
                            wordcount[source]+=1
            assert all(s==signatures[0] for s in signatures) and all(len(x)==1 for x in signatures[0][1]) and len(signatures[0][2])==1,(c,fr,signatures)
    assert len(qs)==400 and len({x['case_id'] for x in qs})==len(qs)
    qp=D/'questions.jsonl';write_lines(qp,qs);h=file_sha(qp);orig=read(PARENT/'protocol.json');s=orig['analysis']['selection'];vv=versions();width=16*((max(q['token_count'] for q in qs)+12+15)//16)
    cfg=dict(rules=RULE,versions=vv,units=s['units'],choices=s['choices'],width=width,batch=8,groups=pairs,titles=titles,
        parent=previous['run'],baseline=file_sha(PARENT/'case_results.jsonl'),baseline_folder=PARENT.relative_to(ROOT).as_posix(),
        material=file_sha(MATERIAL/'conclusion.json'),file_prefix='entry',scope=RULE['scope'])
    p=orig|dict(title='登记表中按位置取词：旗名语境与词类的正交对照',objective='旗名语境和词类对表格转写、反向、单位置有何影响？',principle=RULE['design'],hypothesis=RULE['prediction'],criteria=RULE['prediction'],alternatives=RULE['scope'],entrypoint_sha256=file_sha(ENTRY),
        dataset=orig['dataset']|dict(id='entry-context-vocabulary',content_sha256=h,questions_file_sha256=h,case_count=len(qs),split_manifest_sha256=digest([(q['case_id'],q['pair']) for q in qs]),exposure=RULE['sample']),
        acquisition=orig['acquisition']|dict(code_sha256=digest(vv),entrypoint_sha256=file_sha(ENTRY),inputs_sha256=digest([q['input_ids'] for q in qs]),questions_file_sha256=h,environment_sha256=digest(runtime_identity()),generation=dict(script_args=['collect'],greedy=True,max_new_tokens=12,width=width,batch=8,thinking=False)),
        analysis=orig['analysis']|dict(method_version=METHOD,selection=cfg,code_sha256=digest(vv),scoring_sha256=digest(RULE)))
    validate_plan(p);save(D/'plan.json',p);print(len(qs),dict(wordcount),titles,width,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='collect':base.collect(versions,PARENT,MATERIAL)
