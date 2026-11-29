"""Find new same-trial matched accessions, audit old fields, and retain provenance."""
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import sys
from urllib.parse import urlencode
import numpy as np
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
import fruit_history_sources as H
from fruit_history_match import DEST as MATCH,rows
from deploy.test_archive_client import Client,save
from deploy.storage_policy import checked_dir
from shared.dist_protocol.test_archive import file_sha,digest

OUT=H.OUT.parent/'fruit_query_components_v1'
OLD=H.WORK/'run-yxdpluw8'
FIND=H.WORK/'run-nchhoub9'
METHOD='cgn-query-swap-three-position-components.v1'
def prepare(token):
    checked_dir(OUT,3*2**30,operation='品系竞争来源复核与新材料冻结')
    c=Client(token_file=token);queries=[]
    for key,term in [('method',METHOD),('q','竞争行'),('q','查询交换'),('q','剂量'),('q','品系'),('q','QK'),('q','同属')]:
        q=c.request('/runs?'+urlencode({key:term,'limit':35}));queries.append(dict(term=term,total=q['total'],ids=[(i['id'],i.get('title')) for i in q['items']]))
    if queries[0]['total']:raise RuntimeError('Review existing exact method first')
    parents={};fields={}
    for w in (MATCH,H.PARENT,OLD,FIND):
        id=H.read(w/'conclusion.json')['run'];ack=c.request('/runs/'+id+'/receipt?verify=true')
        assert ack['readback_verified'] and not ack['missing_core_roles']
        artifacts={a['name']:a['sha256'] for a in ack['artifacts']}
        names=['questions.jsonl','case_results.jsonl','conclusion.json']
        if w==MATCH:names+=['pairs-before-outcomes.json']
        if w in (OLD,FIND):
            for n in artifacts:
                if n.endswith('.npz'):
                    names.append(n)
                    with np.load(w/n,allow_pickle=False) as z:fields[w.name+'/'+n]=list(z.files)
        for n in names:assert file_sha(w/n)==artifacts[n]
        parents[w.name]=dict(run=id,receipt=ack['receipt_sha256'],objects={n:artifacts[n] for n in names})
    save(OUT/'history.json',dict(queries=queries,parents=parents,old_arrays=fields,missing='Archived native head channels, two region masses, source_channels and clean/corrupted GUA lack per-position values and both Q vectors. Cannot split natural query output change exactly or rerun matched directions from those arrays.',increment='Original declared 192 linked questions for exact recovery, plus only previously unused target trials and accessions for testing same-dose directional contrasts.'))
    # Existing per-trial capacity census already excluded the earlier cultivar panel. Never inspect later hues in matching.
    pairs=H.read(MATCH/'pairs-before-outcomes.json');trials={m['experiment'] for pair in pairs for m in pair['members']}
    ids={m['id'] for pair in pairs for m in pair['members']};aliases={m['alias'] for pair in pairs for m in pair['members']}
    gs=defaultdict(list);skip=Counter()
    for x in rows(MATCH/'case_results.jsonl'):
        reason=x['missing'] or ('seen current trial' if x['experiment'] in trials else 'seen accession or alias' if x['id'] in ids or x['alias'] in aliases else None)
        if reason:skip[reason]+=1
        else:gs[x['experiment'],x['crop'],x['early']].append(x)
    edges=[]
    for gsrows in gs.values():
        for a,b in combinations(gsrows,2):
            if a['alias']!=b['alias'] and a['id']!=b['id'] and a['prior']!=b['prior']:edges.append((a,b))
    # Maximise coverage of whole current trials, then pair count, without using future labels.
    best=[];objective=(-1,-1)
    for seed in range(24):
        pool=sorted(edges,key=lambda p:digest([seed,p[0]['case_id'],p[1]['case_id']]))
        seen=set();picked=[];counts=Counter()
        while len(picked)<24:
            available=[p for p in pool if all(x['id'] not in seen and x['alias'] not in seen for x in p)]
            if not available:break
            a,b=min(available,key=lambda p:counts[p[0]['experiment']]);picked.append([a,b]);counts[a['experiment']]+=1
            for x in (a,b):seen.update((x['id'],x['alias']))
        rank=(min(6,len(counts)),len(picked))
        if rank>objective:objective=rank;best=picked
    selected=[dict(id=digest(['new-cgn-3146',a['case_id'],b['case_id']])[:16],members=[a,b]) for a,b in best]
    unique_trials=sorted({p[0]['experiment'] for p in best})
    save(OUT/'new-material.json',dict(pairs=selected,current_trials=unique_trials,unused_case_count=sum(map(len,gs.values())),opportunities=len(edges),excluded=skip,eligible=len(best)>=24 and len(unique_trials)>=6,gate='Before matching: 24 disjoint accession pairs and >=6 unseen target trials at the same crop, trial and early hue, with differing older hues. No screening by target outcome. Old 192 give diagnostic intervention support only.'))
    print('matched',len(selected),'pairs',len(unique_trials),'current trials;',len(edges),'permitted pairs before disjoint matching',flush=True)

if __name__=='__main__':prepare(sys.argv[1])
