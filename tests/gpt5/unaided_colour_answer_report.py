"""Apply the frozen extractor, compare masked readings and retain original model evidence."""
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
import csv
import json
import shutil
import subprocess
import sys

from unaided_colour_answer_audit import ENTRY,METHOD,OUT,PARENT,PARENT_FILES,PARSER,ROOT,digest,file_sha,lines,read,save,write_lines
from unaided_colour_answer_parser import BASIC,interpret
from fresh_identity_view import PAGE

OLD_HITS={'原词命中','等义拼写','短语命中'}

def review_parent(summary):
    parent=read(PARENT/'closeout.json')['run']
    hist=read(OUT/'history.json')['receipts'][parent]['files']
    assert all(file_sha(PARENT/n)==hist[n] for n in PARENT_FILES)
    plan=read(OUT/'protocol.json')
    assert plan['analysis']['selection']['parser']==file_sha(PARSER)
    assert plan['analysis']['code_sha256']==digest([file_sha(ENTRY),file_sha(PARSER)])
    assert digest(plan)==read(OUT/'preflight.json')['plan_sha256']
    assert summary['families']==20 and summary['questions']==80

def collect():
    from transformers import AutoTokenizer
    from unaided_request_pilot import MODEL
    previous=read(PARENT/'conclusion.json');review_parent(previous)
    q=lines(OUT/'questions.jsonl');old=lines(PARENT/'case_results.jsonl')
    raw=lines(PARENT/'native-answers.jsonl');native=read(PARENT/'native.json')
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    with (OUT/'masked-reading.tsv').open(encoding='utf8') as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    blinded={r['key']:r['reading'] for r in rows}
    expected={r['key'] for r in read(OUT/'masked.json')['rows']}
    assert len(rows)==len(blinded) and set(blinded)==expected
    assert set(blinded.values())<=set(BASIC)|{'truncated','no_basic'}
    ridge=previous['provenance']
    results=[]
    for question,record,model in zip(q,old,raw,strict=True):
        assert question['case_id']==record['case_id']==model['case_id'] and model['generated_ids']==record['generated_ids']
        out={}
        for cap in (8,32):
            token_ids=model['generated_ids'][:cap];ended=token_ids[-1] in native['eos']
            observed=tok.decode(token_ids[:-1] if ended else token_ids,skip_special_tokens=False)
            earlier=record['budget'][str(cap)]
            assert (observed,ended)==(earlier['output'],earlier['eos'])
            status=interpret(observed,ended,question['noun'],question['attribute'])
            marker=digest(['3196',observed,ended])[:12]
            coded=blinded[marker] if question['attribute']=='color' else None
            ref=question['expected'] if question['attribute']=='color' else None
            out[str(cap)]=status|dict(raw=observed,mask_reading=coded,original=earlier['label'],
                old_hit=earlier['label'] in OLD_HITS if ref else None,
                hit=bool(status['value']==ref) if ref else None,
                original_single=bool(ended and observed.strip().lower() in (*BASIC,'grey')))
        results.append(dict(case_id=record['case_id'],noun=question['noun'],frame=question['frame'],attribute=question['attribute'],
            reference=question['expected'] if question['attribute']=='color' else None,human_distribution=question['reference'] if question['attribute']=='color' else None,
            family=question['family_id'],generated_ids=model['generated_ids'],prompt=question['prompt'],provenance=ridge,budget=out))
    return results


def summarize(rows):
    cells=[]
    for cap in (8,32):
        for frame in (0,1):
            for arm in ('color','shape'):
                group=[r['budget'][str(cap)] for r in rows if r['frame']==frame and r['attribute']==arm]
                n=len(group);ended=sum(v['eos'] for v in group)
                h=sum(v['hit'] is True for v in group);one=sum(v['single_colour'] for v in group)
                shape=sum(v['reason']=='noncolour_response' for v in group)
                cells.append(dict(cap=cap,frame=frame,arm=arm,n=n,eos=ended,old=sum(v['old_hit'] is True for v in group) if arm=='color' else None,
                    hit=h if arm=='color' else None,old_single=sum(v['original_single'] for v in group) if arm=='color' else None,
                    single=one if arm=='color' else None,shape=shape if arm=='shape' else None,
                    gate=ended/n>=.90 and (h/n>=.65 and one/n>=.85 if arm=='color' else shape/n>=.75),reasons=dict(Counter(v['reason'] for v in group))))
    full=[r['budget']['32'] for r in rows if r['attribute']=='color' and r['budget']['32']['eos']]
    pos=sum(v['mask_reading'] in BASIC for v in full)
    credited=sum(v['value'] is not None for v in full)
    tp=sum(v['mask_reading']==v['value'] and v['value'] is not None for v in full)
    fb=sum(v['value'] is not None and v['value']!=v['mask_reading'] for v in full)
    false_cut=sum(not v['eos'] and v['value'] is not None for r in rows for v in r['budget'].values())
    precision=tp/credited if credited else None;recall=tp/pos if pos else None
    metrics=dict(completed=len(full),positive_annotations=pos,recognized=credited,correct_extractions=tp,false_credit=fb,truncated_credit=false_cut,
        precision=precision,recall=recall,pass_calibration=bool(precision is not None and recall is not None and precision>=.95 and recall>=.9 and fb==false_cut==0))
    return cells,metrics


def analyse():
    with (OUT/'output.log').open('a',encoding='utf8') as f,redirect_stdout(f):
        print('Verified source registration and frozen measurement before reading outputs.',flush=True)
        rows=collect();cells,metrics=summarize(rows)
        prov=read(PARENT/'conclusion.json')['provenance'].copy()
        git=['git','-c','safe.directory='+ROOT.as_posix()]
        prov.update(git_sha=subprocess.check_output(git+['rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                    git_dirty=bool(subprocess.check_output(git+['status','--short'],cwd=ROOT)),seed=3196)
        for r in rows:r['provenance']=prov
        budget=next((c for c in (8,32) if all(v['gate'] for v in cells if v['cap']==c)),None)
        s=dict(run=read(OUT/'registration.json')['id'],parent=read(PARENT/'closeout.json')['run'],cases=len(rows),
            independent_nouns=len({r['family'] for r in rows}),cells=cells,calibration=metrics,diagnostic_common_budget=budget,
            old_common_budget=read(PARENT/'conclusion.json')['minimum_budget'],provenance=prov,forward_calls=0)
        write_lines(OUT/'case_results.jsonl',rows);save(OUT/'conclusion.json',s)
        print('Re-decoded 160 prefixes and endings; interpretation on discovery:',metrics,'common budget:',budget,flush=True)

if __name__=='__main__':analyse()
