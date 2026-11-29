"""Freeze a word-sense inventory and cross-frame predictions on existing measured nouns."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import re
import shutil
import sys
from fine_colour_history import D,PARENT,TITLE,WHY,METHOD,Client,read,save,checked_dir,file_sha
from unaided_colour_memory import ROOT,MODEL,WORDNET,WN_SHA,COLORS,lines,write_lines,digest,validate_plan
from within_class_colour import taxonomy

ENTRY=Path(__file__).resolve()
RULE=dict(
 inventory='All ordinary noun hyponym descendants of WordNet 3.0 chromatic_color.n.01 or achromatic_color.n.01, excluding both roots and every sense with an 11-basic-colour lemma or grey. Lower-case alphabetic one-word spellings; identical spelling only once across senses. Within each exact chat prefix, the suffix must be exactly one new token with no leading space, unchanged prompt token IDs and the same token ID for every prompt. Keep all exclusions, noun sense IDs and glosses, multiple noun senses. An output token need not mean its colour sense. Separately use one unprefixed lower-case token per human basic hue as reference; calibrate all historical 11 pooled colour groups by their old spelling choices.',
 material='All 154 rows, 77 physical names, 66 preselected family representatives, inherited discovery/replication split. No new generation. The external human reference and identity may be used to match analysis controls; never shown to model. Previously exposed historical panel; new target vectors and confirmatory analysis only. Keep raw data for nonrepresentative, ineligible and negative cases.',
 calibration='Original model snapshot/tokenizer, BF16 stored post-B39 answer position, model.norm and lm_head only. Use original 8 x 5120 CUDA kernel; require exact all first argmax IDs, max absolute error <=1e-5 on every historical 11-colour group after original FP32 logsumexp; decode input and output, including EOS. No new labels or full-vocabulary equality claims on missing historical logits. If technical gate fails diagnose numerical implementation, keep failure artifacts. Save lossless reconstructed full vocabulary and raw parent-state reference.',
 matches='On the inherited replication representatives require >=2 different discovery families with the same human hue and >=2 replication families of this hue. Pick wrong donor only among same-hue discovery representatives, minimum WordNet graph distance through a common hypernym, then absolute difference of object token counts in frame 0, spelling length difference, digest. Distinct family forced; yields nearest available semantic peer, not necessarily a near-synonym. Record peer distance and missing cells. Historical comparison replicates are families, not colour words.',
 forecast='Target y is the vector of each eligible bare fine-colour token logit minus the bare human-colour logit. Test both question directions independently. Estimate per-human-hue, per-word source and target means from discovery representatives alone. Estimate one common scalar slope per direction from pooled within-hue discovery covariation on eligible discovery hues (>=2), clipped to [0,1]. Own and wrong each use target mean plus slope times source-minus-source-mean. Baselines: human-hue target mean; global discovery target mean; same-object 11 basic pooled source logit differences versus its human pooled score fed to a discovery-only within-hue standardized ridge (alpha 1, intercept group mean, all 11 inputs). No evaluation target in any coefficient, match or forecast. Save prediction payloads and hashes for both directions prior to comparison with target values. Use the source in each of the two distinct forecasting tasks; neither is an untouched experiment.',
 metrics='Over candidate words compute per-family RMSE separately uncentered and after subtracting each vector’s across-word mean (removes basic-colour denominator and overall fine-word drift). Compare actual RMSE advantage of own vs each of four baselines on exactly the same eligible replication families. Primary requires >=12 eligible fine words, >=24 families, >=3 human colours; average centred RMSE gain >=.05 logit against each baseline each direction, all simultaneous lower bounds >0 via family-paired bootstrap (50,000 replicates, seed 3259, two-sided 95% Bonferroni across eight contrasts). Both directions must also beat within-reference shuffled identity on centred RMSE, one-sided p<=.025 each, 3999 replicates, seed 3259, shuffle source donors only within replication hue, shared shuffle across directions. Report raw estimates and intervals separately, matched distance, discordant families, fine lexicon winner vs actual vocabulary winner and sample limits. A failure does not override parent primary result or indicate absence of object information.',
 scope='Only relative preference over the measured lower-case single-token inventory in these historical wordings. Does not test actual colours of individual objects, adjective-only senses, lexical multi-token strings or long-term parameter storage.')
def lexical_and_donors():
    from transformers import AutoTokenizer
    assert file_sha(WORDNET/'wordnet.zip')==WN_SHA
    qs=lines(PARENT/'panel.jsonl');items=lines(PARENT/'items.jsonl')
    idx,syn,canon,_=taxonomy()
    roots={idx[k] for k in ('chromatic_color.n.01','achromatic_color.n.01')}
    @lru_cache(None)
    def ancestors(off):
        out={off:0}
        for parent in syn[off][1]:
            for k,d in ancestors(parent).items():out[k]=min(out.get(k,10000),d+1)
        return out
    senses=defaultdict(list);names=defaultdict(set)
    for off,(ws,_,gloss,_) in syn.items():
        for w in ws:names[w.lower()].add(off)
        if off in roots or not roots.intersection(ancestors(off)):continue
        for w in ws:senses[w.lower()].append(dict(sense=canon.get(off,off),offset=off,gloss=gloss,basic=bool(set(v.lower() for v in ws)&(set(COLORS)|{'grey'}))))
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    def next_id(w):
        bare=tok.encode(w,add_special_tokens=False)
        if len(bare)!=1:return None,'词形需要多个 token'
        for q in qs:
            if tok.encode(q['actual_input']+w,add_special_tokens=False)!=q['input_ids']+bare:return None,'真实提示边界产生了不同分词'
        return bare[0],None
    basic={}
    for w in COLORS:
        i,why=next_id(w);assert not why;basic[w]=i
    words=[];excluded=[]
    for w,ss in sorted(senses.items()):
        reasons=[]
        if not re.fullmatch('[a-z]+',w):reasons.append('复合或非纯字母词形')
        if all(s['basic'] for s in ss) or w in set(COLORS)|{'grey'}:reasons.append('基本色词或其同义义项')
        i=None
        if not reasons:
            i,reason=next_id(w)
            if reason:reasons.append(reason)
        row=dict(word=w,id=i,senses=ss,noun_senses=len(names[w]),reasons=reasons)
        (excluded if reasons else words).append(row)
    assert len({w['id'] for w in words})==len(words) and not set(basic.values())&{w['id'] for w in words}
    save(D/'lexicon.json',dict(roots=sorted(roots),wordnet=WN_SHA,basic=basic,words=words,excluded=excluded))
    fit=[r for r in items if r['primary'] and r['split']=='discovery']
    held=[r for r in items if r['primary'] and r['split']=='replication']
    lengths={q['noun']:len(q['span']) for q in qs if q['frame']==0}
    match={}
    for r in items:
        name=r['noun'];c=r['R'];eligible=[d for d in fit if d['R']==c and d['family_id']!=r['family_id']]
        reasons=[]
        if not r['primary']:reasons.append('同家族补充物名')
        if r['split']!='replication':reasons.append('发现家族用于拟合')
        if len(eligible)<2:reasons.append('同色发现供体不足两族')
        if sum(h['R']==c for h in held)<2:reasons.append('同色复核家族不足两族')
        def distance(d):
            a,b=ancestors(r['offset']),ancestors(d['offset'])
            return min((a[k]+b[k] for k in a.keys()&b.keys()),default=10000)
        donor=min(eligible,key=lambda d:(distance(d),abs(lengths[name]-lengths[d['noun']]),abs(len(name)-len(d['noun'])),digest([3259,name,d['noun']]))) if eligible else None
        match[name]=dict(eligible=not reasons,reasons=reasons,donor=donor['noun'] if donor else None,distance=distance(donor) if donor else None,donor_count=len(eligible))
    save(D/'matches.json',match)
    return len(words),sum(m['eligible'] for m in match.values())

def freeze(token):
    if (D/'registration.json').exists():return print(read(D/'registration.json')['id'])
    hist=read(D/'history.json');assert hist['queries'][0]['total']==0
    for n,h in hist['parents'][PARENT.name]['hashes'].items():assert file_sha(PARENT/n)==h
    checked_dir(D,1024**3,operation=TITLE);nwords,nfamilies=lexical_and_donors()
    for n in ('questions.jsonl','panel.jsonl','items.jsonl','wordnet-license.txt'):shutil.copyfile(PARENT/n,D/n)
    deps={n:file_sha(ENTRY.with_name(n)) for n in ('fine_colour_history.py','fine_colour_readout.py','fine_colour_score.py','within_class_colour.py')}
    p=read(PARENT/'protocol.json');code=file_sha(ENTRY)
    sel=dict(rules=RULE,dependencies=deps,wordnet=WN_SHA,lexicon=file_sha(D/'lexicon.json'),match=file_sha(D/'matches.json'),history=file_sha(D/'history.json'),parents=hist['parents'],panel=file_sha(D/'panel.jsonl'))
    plan=p|dict(title=TITLE,objective=WHY,principle=RULE['forecast'],hypothesis='固定典型色后，同物名跨问法的词表细节仍优于同色错名和基本色输入。',criteria=RULE['metrics'],alternatives=RULE['scope'],
        entrypoint_sha256=code,execution_args=['run'],analysis=dict(method_version=METHOD,selection=sel,code_sha256=digest([code,deps]),scoring_sha256=deps['fine_colour_score.py'],required_artifact_roles=['questions','case_results','results','native_field']))
    validate_plan(plan);save(D/'protocol.json',plan);c=Client(token_file=token);pf=c.preflight(plan);save(D/'preflight.json',pf)
    parent=hist['parents'][PARENT.name]['run']
    assert any(m['run_id']==parent and 'same_acquisition_key' in m['reasons'] for m in pf['matches']) and not any('same_analysis_key' in m['reasons'] for m in pf['matches'])
    reg=c.start(pf,'fine-colour-'+digest(plan)[:18],'analysis_only',WHY,parent);save(D/'registration.json',reg);shutil.copyfile(ENTRY,D/'test.py');print(reg['id'],nwords,nfamilies,flush=True)

def run():
    p=read(D/'protocol.json');sel=p['analysis']['selection']
    assert read(D/'registration.json')['state']=='running' and digest(p)==read(D/'preflight.json')['plan_sha256']
    assert file_sha(ENTRY)==p['entrypoint_sha256'] and file_sha(D/'matches.json')==sel['match'] and file_sha(D/'lexicon.json')==sel['lexicon']
    assert all(file_sha(ENTRY.with_name(n))==h for n,h in sel['dependencies'].items())
    from fine_colour_readout import collect
    from fine_colour_score import evaluate
    collect();evaluate()
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='run':run()
