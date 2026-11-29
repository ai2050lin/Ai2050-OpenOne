"""Check a frozen CUB panel for name leakage and archive overlap without replacing test cases."""
from collections import Counter
from zipfile import ZipFile
import sqlite3
import sys
from bird_part_material import ROOT,OUT,read,save,file_sha
from bird_part_measure import normalize
from build_object_colour_index import DB

# These transparent compounds escape a standalone-word screen. Eared has no red-colour morpheme.
COMPOUNDS=('blackbird','bluebird','redstart','goldfinch','yellowthroat','redpoll','bluebill','whitewing','waxbill','lazuli','bronzed','claycolored','claycoloured')
def audit():
    from within_class_colour import taxonomy
    birds=read(OUT/'birds.json')
    with sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True) as con:
        old=list(con.execute("select distinct e.kind,e.name,e.family from entities e join questions q on q.entity=e.id where e.kind in ('photo sense','human judgement')"))
    measured={normalize(n) for k,n,f in old}
    idx,syn,_,_=taxonomy();als={}
    for kind,n,f in old:
        if kind=='photo sense' and f in idx:
            for w in syn[idx[f]][0]:als[normalize(w)]=f
    extra={}
    for b in birds:
        key=normalize(b['name']);tokens=[t for t in COMPOUNDS if t in key and t!='waxbill']
        reasons=[]
        if tokens:reasons+=['transparent colour cue: '+','.join(tokens)]
        if key in measured:reasons+=['already asked in expanded photo/name archive']
        if key in als or (b['taxon'] and normalize(b['taxon']) in als):reasons+=['WordNet synonym of an archived photo sense']
        if reasons and not b['reasons']:extra[str(b['id'])]=reasons
    s=read(OUT/'train-selected.json');saved=read(OUT/'held-check.json')
    groupviews={'singles':[[r] for r in s['singles']],'rectangles':s['rectangles']}
    report={}
    for key,groups in groupviews.items():
        kept=[];removed=[]
        for group in groups:
            if any(str(r['sid']) in extra for r in group):
                removed.append([r['name'] for r in group]);continue
            kept.append([saved[str(r['sid'])+'/'+'-'.join(map(str,r['parts']))] for r in group])
        passed=sum(all(r['passes'] for r in group) for group in kept)
        metrics={}
        for mode in ('global_','species','part','both'):
            valid=[sum(sum(r['baselines'][mode])/2 for r in g)/len(g) for g in kept if all(r['hold']['n'] for r in g)]
            metrics[mode]=sum(valid)/len(valid) if valid else None
        report[key]=dict(training_frozen=len(groups),audited=len(kept),held_ok=passed,removed=removed,baselines=metrics)
    save(OUT/'identity-audit.json',dict(extra=extra,report=report,distinct_old_names=len(measured),remaining_species=sum(not b['reasons'] and str(b['id']) not in extra for b in birds),scope='Post-run QC of English colour morphemes and exact WordNet synonyms of archived names. Retain original selection and results; remove flagged frozen groups without replacement. Does not exhaust possible folk names or pretraining exposures.'))
    print(report,flush=True)
if __name__=='__main__':audit()
