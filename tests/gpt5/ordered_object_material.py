"""Measure how many real, differently ordered pairs support a matched direction experiment."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from urllib.parse import urlencode
import gzip
import json
import shutil
import sys

import networkx as nx
from flag_band_sources import ROOT,D as FLAGS,read,rows,save,write_lines,digest,file_sha,checked_dir,validate_plan
from deploy.test_archive_client import Client

D=FLAGS.parent/'ordered_object_cues_v1'
BIRDS=FLAGS.parent/'bird_part_material_v1'
PARENT=ROOT/read(FLAGS/'model/closeout.json')['work']
ENTRY=Path(__file__).resolve()
METHOD='real-stripe-donor-capacity.v1'
RULE=dict(flags='Only use flags with an actual answer in Phase 3164. No reserve-B identity may act as target or donor. Find every different identity of the same axis and identical multiset incl repetitions, whose canonical sequence differs. The special mirror comparison additionally requires exact reversal. Enumerate all edges; select deterministic maximum cardinality non-overlapping pairs. Compare independence at the physical geometry-family level, all earlier outputs remain exposed. List unpaired cases.',
 birds='Fallback material audit only: all 200 CUB species, original bird identities, same photograph with two visible body parts and a strict single basic colour for both. All 21 anatomical pairs, reported separately. Require at least 6 qualifying photos in each original train/test partition, unambiguous training mode covering >=75%, test coverage of that exact ordered two-colour pair >=75%, no source name exclusion, and distinct colours. Reverse donor must be another real species of a different genus for precisely those two anatomical parts. Compute upper bound on disjoint species pairs and disjoint genera per fixed anatomical comparison; compare with same-species photo support and keep exceptions. Do not select or test model behavior from these references.',
 gate='Exploratory explicit, swapped and noncolor controls can use any open matched flag pairs, both objects/directions. Confirmatory stage needs >=12 disjoint pairs spanning at least six independent family pairs and two independent wordings in each of discovery and holdout. For bird species held at genus level even two 12-pair panels require 24 disjoint species pairs overall. Anatomical strata sharing individuals do not add independent examples. Report type of independence separately. 12 independent pairs provide one-sided sign-test power of about .56 at true directional rate .8 at alpha .025.')


def setup(client):
    checked_dir(D,250*2**20,operation='条带与羽区错配材料核查')
    history=read(D/'history.json')
    assert history['matches'][0]['total']==history['matches'][1]['total']==0
    bird=read(BIRDS/'closeout.json');ack=client.request('/runs/'+bird['run']+'/receipt?verify=true')
    assert ack['readback_verified'] and ack['receipt_sha256']==bird['receipt']
    files={x['name']:x['sha256'] for x in ack['artifacts']}
    for w,k,which in [(PARENT,'case_results.jsonl','model'),(PARENT,'questions.jsonl','model'),(FLAGS,'case_results.jsonl','world')]:
        assert file_sha(w/k)==history['parent'][which]['artifacts'][k]
    for n in ('birds.json','case_results.jsonl.gz'):assert files[n]==file_sha(BIRDS/n)
    ids=sorted({r['code'] for r in rows(PARENT/'case_results.jsonl') if 'output' in r})
    identity=[dict(case_id='flag/'+c,code=c) for c in ids]+[dict(case_id='bird/'+str(b['id']),id=b['id']) for b in read(BIRDS/'birds.json')]
    write_lines(D/'questions.jsonl',identity)
    src=dict(physical_flags=history['parent']['world']['artifacts']['case_results.jsonl'],flag_cases=file_sha(PARENT/'case_results.jsonl'),flag_questions=file_sha(PARENT/'questions.jsonl'),bird_run=bird['run'],bird_receipt=bird['receipt'],birds=files['birds.json'],photos=files['case_results.jsonl.gz'])
    old=read(FLAGS/'protocol.json');h=file_sha(ENTRY);content=digest(src)
    p=old|dict(title='同色异序的真实物品能组成多少独立对照：条带与同图羽区',objective='严格同组成色、同测量位置与不同排列的参照和控制容量',principle=RULE['flags']+' '+RULE['birds'],hypothesis='不同名称的数量可能远大于可用于检验顺序的独立材料数量。',criteria=RULE['gate'],family_ids=['real-object-color','band-order-position','matched-source-sequence'],entrypoint_sha256=h,
        dataset=old['dataset']|dict(id='published-flag-band-and-same-photo-bird-donors',content_sha256=content,case_count=len(identity),split_manifest_sha256=file_sha(D/'questions.jsonl')),
        acquisition=old['acquisition']|dict(model_id='图册条带与照片部位参照（CPU）',model_snapshot=content,inputs_sha256=content,code_sha256=h,capture=dict(layers=['reference'],readouts=['each named object / observed same-photo part pair'],boundary=RULE['birds'])),
        analysis=dict(method_version=METHOD,code_sha256=h,scoring_sha256=digest(RULE),selection=dict(rules=RULE,source=src),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(p);save(D/'protocol.json',p);fp=client.preflight(p);save(D/'preflight.json',fp)
    rid='ordered-donors-'+digest(p)[:19];save(D/'registration.json',client.start(fp,rid,'new_acquisition','核对有同色异序真实对照的独立对象和部位，复用已开封旗帜和实测鸟类照片。'))


def disjoint(edges):
    g=nx.Graph();g.add_edges_from(sorted(set(tuple(sorted(e)) for e in edges)))
    # An explicit integer weight breaks ordinary ties; cardinality has highest priority.
    for i,(a,b) in enumerate(sorted(g.edges())):g[a][b]['weight']=2**i
    return sorted(sorted(e) for e in nx.max_weight_matching(g,maxcardinality=True))


def run():
    p=read(D/'protocol.json');assert p['entrypoint_sha256']==file_sha(ENTRY)
    questions=rows(D/'questions.jsonl');allowed={q['code'] for q in questions if 'code' in q}
    objects=[r for r in rows(FLAGS/'case_results.jsonl') if r['case_id'] in allowed]
    assert len(objects)==len(allowed) and all(not r['missing'] for r in objects)
    flags=[];edges=[];mirror=[]
    for r in objects:
        ref=r['reference'];seq=ref['seq'];donors=[]
        for v in objects:
            s=v['reference']['seq']
            if v['reference']['axis']==ref['axis'] and s!=seq and Counter(seq)==Counter(s):
                donors.append(v['case_id']);edge=tuple(sorted([r['case_id'],v['case_id']]));edges.append(edge)
                if s==seq[::-1]:mirror.append(edge)
        flags.append(dict(case_id='flag/'+r['case_id'],code=r['case_id'],name=r['name'],family=r['family'],seq=seq,axis=ref['axis'],donors=donors,missing=None if donors else '已开封同轴图样中没有同一颜色多重集但次序不同的另一面旗。'))
    same=disjoint(edges); exact=disjoint(mirror)
    species=read(BIRDS/'birds.json');photos=defaultdict(lambda:defaultdict(list));seen_parts=set()
    with gzip.open(BIRDS/'case_results.jsonl.gz','rt',encoding='utf8') as stream:
        for line in stream:
            r=json.loads(line);valid=sorted((v['part'],v['strict']) for v in r['parts'] if v['visible'] and v['strict'])
            for (a,c),(b,d) in combinations(valid,2):
                name=a+'/'+b;seen_parts.add(name);photos[r['sid'],name][r['split']].append((c,d,r['id']))
    birds=[];by=defaultdict(list)
    for b in species:
        obj=dict(case_id='bird/'+str(b['id']),**b,pairs={})
        for parts in sorted(seen_parts):
            counts=photos[b['id'],parts]
            train=Counter((c,d) for c,d,_ in counts['train'])
            rank=train.most_common();seq=rank[0][0] if rank else None
            stats={};fail=list(b['reasons'])
            if not seq or seq[0]==seq[1] or (len(rank)>1 and rank[1][1]==rank[0][1]):fail.append('无唯一异色训练顺序')
            for split in ('train','test'):
                obs=counts[split];hits=[i for c,d,i in obs if (c,d)==seq];miss=[i for c,d,i in obs if (c,d)!=seq]
                stats[split]=dict(n=len(obs),hits=len(hits),examples=hits[:3],counterexamples=miss)
                if len(obs)<6 or len(hits)<.75*len(obs):fail.append(split+'：可见照片数或一致率不足')
            obj['pairs'][parts]=dict(seq=seq,support=stats,missing=fail)
            if not fail:by[parts].append((b['id'],b['genus'],seq))
        birds.append(obj)
    per={}
    for parts in sorted(seen_parts):
        ed=[];ge=[]
        for (i,g,a),(j,h,b) in combinations(by[parts],2):
            if g!=h and a==b[::-1]:ed.append((i,j));ge.append((g,h))
        per[parts]=dict(eligible=len(by[parts]),species_pairs=disjoint(ed),genus_pairs=disjoint(ge),eligible_edges=len(ed))
    report=dict(run=read(D/'registration.json')['id'],flags=len(flags),with_donor=sum(bool(r['donors']) for r in flags),edges=len(set(edges)),disjoint=same,mirror=exact,birds=len(birds),anatomies=per)
    write_lines(D/'case_results.jsonl',flags+birds);save(D/'conclusion.json',report)
    print(json.dumps(dict(open=report['flags'],matched=report['with_donor'],pairs=same,mirror=exact,bird={k:len(v['species_pairs']) for k,v in per.items() if v['species_pairs']})),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='register':setup(Client(token_file=sys.argv[2]))
    elif sys.argv[1]=='run':run()
