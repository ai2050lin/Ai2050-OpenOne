"""Reconcile each real indexed human entry with two known prior Qwen name inventories."""
import hashlib
import json
import re
import subprocess
import sys
import unicodedata
from collections import Counter,defaultdict
from contextlib import redirect_stdout
from pathlib import Path

from memory_colours_novelty import OUT,SURVEYS,ENTRY,ROOT,WN_SHA,WORDNET,COLORS,read,save,file_sha,lines,normalized,taxonomy,write_lines
from unaided_colour_memory import CUES

def publisher_rows():
    try:
        from pypdf import PdfReader
    except ModuleNotFoundError:
        bundled=Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/python/Lib/site-packages'
        sys.path.append(str(bundled))
        from pypdf import PdfReader
    doc=PdfReader(OUT/'publisher.pdf')
    page=doc.pages[11].extract_text(extraction_mode='layout')
    assert 'Table 5: The 109 entries in the Memory Colors dataset.' in page
    out={}
    for line in page.splitlines():
        if not re.match(r'^\s*\d+\s{2,}',line):continue
        indices=list(re.finditer(r'(?<!\S)\d{1,3}(?!\S)',line))
        assert len(indices) in (1,2)
        for j,index in enumerate(indices):
            i=int(index[0]);lim=indices[j+1].start() if j+1<len(indices) else len(line)
            cols=re.split(r'\s{2,}',line[index.end():lim].strip())
            assert i not in out and len(cols) in (2,3),[i,cols]
            name=unicodedata.normalize('NFKC',cols[-2]);col=cols[-1].strip()
            assert ('gray' if col=='grey' else col) in COLORS
            out[i]=dict(index=i,noun=name,descriptor=cols[0] if len(cols)==3 else '',author_colour=col,reference='gray' if col=='grey' else col,
                page=12,source_key=f'Table 5 row {i}')
    assert set(out)==set(range(1,110))
    return [out[i] for i in sorted(out)]

def pair_ceiling(rows):
    colors=Counter(r['reference'] for r in rows);n=len(rows)
    return dict(n=n,colors=dict(colors),upper=min(n//2,n-max(colors.values(),default=0)))

def measure():
    assert read(OUT/'registration.json')['state']=='running'
    plan=read(OUT/'protocol.json');assert file_sha(Path(__file__))==plan['analysis']['selection']['material_code']
    assert file_sha(OUT/'publisher.pdf')==read(OUT/'source.json')['sha256'] and file_sha(WORDNET/'wordnet.zip')==WN_SHA
    with (OUT/'output.log').open('a',encoding='utf8') as log,redirect_stdout(log):
        idx,syn,_,_=taxonomy();known=defaultdict(list);alias=defaultdict(set);seenrows={}
        for folder in SURVEYS:
            for n,sha in read(OUT/'history.json')['parents'][folder.name]['files'].items():assert file_sha(folder/n)==sha
            actual={r['case_id'] for r in lines(folder/'case_results.jsonl') if isinstance(r.get('output'),str) or r.get('generated_ids')}
            survey=read(folder/'server-receipt.json')['run_id'];seenrows[survey]=0
            for q in lines(folder/'questions.jsonl'):
                if q['case_id'] not in actual:continue
                n=normalized(q['noun']);seenrows[survey]+=1
                known[n].append(dict(run=survey,id=q['case_id'],noun=q['noun']))
                sid=q.get('family_id')
                if sid not in idx:continue
                for word in syn[idx[sid]][0]:
                    alias[normalized(word)].add((n,sid))
        assert len(known)>1300
        rows=publisher_rows();freq=Counter(normalized(r['noun']) for r in rows)
        command=['git','-c','safe.directory='+ROOT.as_posix()]
        prov=dict(git_sha=subprocess.check_output(command+['rev-parse','HEAD'],cwd=ROOT,text=True).strip(),git_dirty=bool(subprocess.check_output(command+['status','--short'],cwd=ROOT)),
            model_path='CPU-only human Table 5 and archived Qwen name exposure',model_revision=plan['acquisition']['model_snapshot'],seed=3197)
        for r in rows:
            n=normalized(r['noun']);r['case_id']=str(r['index']);r['normalized']=n
            r['prior']=known.get(n,[]);r['alias_matches']=sorted(alias[n]);r['literal_candidate']=not r['prior']
            r['excluded']=[]
            if r['prior']:r['excluded'].append('旧题使用同一完整名称')
            if r['alias_matches']:r['excluded'].append('名称是旧调查已标词义的词典别名')
            if freq[n]>1:r['excluded'].append('本表同名')
            if any(c in n for c in CUES):r['excluded'].append('名称含已登记颜色线索字符串')
            r['strict_candidate']=not r['excluded']
            r['prior_scope']='两项已核对的模型调查；其他档案和封存集未用于确认新颖性。'
            r['model_values']=None;r['missing']='本轮只检查独立材料容量，未向 Qwen 提问。'
            r['provenance']=prov
        subsets={k:pair_ceiling([r for r in rows if r[k]]) for k in ['literal_candidate','strict_candidate']}
        s=dict(run=read(OUT/'registration.json')['id'],source_rows=len(rows),known_names=len(known),measured_prompts=seenrows,
            literal_overlap=sum(bool(r['prior']) for r in rows),counts=subsets,preregistered_pair_target=24,
            capacity_ruled_out=subsets['literal_candidate']['upper']<24 or subsets['strict_candidate']['upper']<24,
            first_upper_below_gate=subsets['literal_candidate']['upper']<24,forward_calls=0,formal_candidate_pairs_verified=0,provenance=prov)
        write_lines(OUT/'case_results.jsonl',rows);save(OUT/'conclusion.json',s)
        print('Source rows',len(rows),'unique historic names',len(known),'pair bounds',subsets,flush=True)

if __name__=='__main__':measure()
