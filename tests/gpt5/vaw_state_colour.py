"""Count and validate name-preserving state/colour contrasts in original VAW annotations."""
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
import json
import sys
import time
import numpy as np
from vaw_colour_polarity import OUT as PRIOR, REV, URL, hues
from dual_name_identity_colour import ROOT,Client,checked_dir,digest,file_sha,read,save,write,validate_plan,exposure
from within_class_colour import taxonomy,normalized
from bird_part_measure import CUES
from deploy.test_archive_client import runtime_identity

OUT=PRIOR.parent/'vaw_state_colour_v1'
ENTRY=Path(__file__).resolve()
METHOD='same-noun-photo-state-colour.v1'
WHY='首次按同一照片实例上独立记录的非颜色状态和色标，把同物名分状态；核对换状态是否稳定换主色，以及相同状态仍异色和不同状态仍同色的反例。'
PAIRS=[('ripe','unripe'),('raw','cooked'),('peeled','unpeeled'),('cut','whole'),('fresh','rotten'),('open','closed'),('empty','full'),('wet','dry'),('clean','dirty'),('lit','unlit'),('on','off'),('new','old'),('broken','intact'),('burning','extinguished'),('inflated','deflated'),('folded','unfolded'),('frozen','melted'),('blooming','wilted')]
SINGLE=['ripe','cooked','peeled','cut','sliced','rotten','open','empty','wet','clean','lit','broken','burnt','rusty','rusted','folded','frozen','melted','blooming','wilted','turned on','turned off']
COLORS='black blue brown gray green orange pink purple red white yellow'.split()
PART=['peel','skin','trunk','wing','leaf','flesh','shell','yolk','white','stem','petal','crown','handle','lid','cap','sleeve','sole']
RULE=dict(unit='Use author train parts 1 and 2 for discovery; val plus test for replication of real-photo reference. Preserve original split and source hashes. Count all observed state attribute frequencies, and a fixed list of exact state contrasts independent of hue labels. For positive-antonym pairs accept exactly one explicitly positive alternative and no direct contradiction. For singly named states require explicit positive vs explicit negative; not ripe and unripe are separate operational definitions. Count every base-colour-labelled object and single vote per image/name/side after averaging over multiple instances and dividing mass over positive colours. Unknown/negative colour never becomes positive; exclude contradictory colours and duplicated instance IDs; exclude overlapping training images from replication. Missing full hue coverage can bias estimates. Same noun across different photos need not be the same specimen.',
  discovery='Report absolute capacity first. Per noun, condition, side and reference split need >=5 distinct images on train and >=3 on replication. On each side unique dominant hue >=.60 and lead over runner-up >=.15. The two sides must differ in both panels and the same ordered two hues must replicate. Also count any observed within-side disagreement and between-side shared hues. Preserve exact same noun prototype even if old. A source is one annotation effort using VG images: not two independent publications. Body-part noun labels without an explicit parent edge cannot identify the physical parent individual.',
  family='For a model panel admit only names with a unique WordNet noun sense, exactly one immediate hypernym, no basic colour cue or earlier exact name/synonym in archived prompts. Split by whole hypernym digest (parity). Require 12 different eligible families on EACH side under the SAME condition; report overall and fresh capacity separately. Only source-supported natural model diagnostic is permitted at this level; real-state causal claim additionally needs independent process/state reference. Otherwise no Qwen or intervention. This is a material census, no retuning on replication.')

def freeze(token):
    checked_dir(OUT,950*2**20,operation='照片物品独立状态与颜色的材料冻结')
    cl=Client(token_file=token);hits=[]
    for key,v in [('method',METHOD),('q','同物名分状态'),('q','成熟状态'),('q','花色与果色'),('q','身体部位'),('q','旗面'),('q','条痕'),('q','VAW'),('q','烹调色度')]:
        res=cl.request('/runs?'+urlencode({key:v,'limit':40}))
        hits.append(dict(term=v,total=res['total'],runs=[(r['id'],r.get('plan',{}).get('title'),r.get('reason')) for r in res['items']]))
    assert hits[0]['total']==0
    parents={}
    for source in ('vaw_colour_polarity_v1','produce_state_colour_v1','plant_part_color_material_v1','bird_part_material_v1','flag_band_order_v1','handbook_streak_registry_v1'):
        v=read(PRIOR.parent/source/'closeout.json')
        if source=='produce_state_colour_v1':v=v['qwen']
        ack=cl.request('/runs/'+v['run']+'/receipt?verify=true')
        assert ack['readback_verified'] and ack['receipt_sha256']==(v.get('receipt') or v['sha'])
        parents[source]=dict(id=v['run'],receipt=ack['receipt_sha256'])
        if source==PRIOR.name:
            hashes={a['name']:a['sha256'] for a in ack['artifacts']}
            for n in ('source.json','LICENSE.md','rankings.json'):assert file_sha(PRIOR/n)==hashes[n]
    save(OUT/'history.json',dict(terms=hits,parents=parents,increment=WHY))
    sources=read(PRIOR/'source.json')
    inputs=[dict(case_id=stem,file=f'data/{stem}.json',url=URL+f'data/{stem}.json',known_sha256=sources.get(f'data/{stem}.json',{}).get('sha256')) for stem in ('train_part1','train_part2','val','test')]
    write(OUT/'questions.jsonl',inputs)
    qa=file_sha(OUT/'questions.jsonl');code=file_sha(ENTRY)
    protocol=read(PRIOR/'protocol.json')|dict(title='同一常见物名在不同可见状态下是否具有不同典型色',objective=WHY,principle=RULE['unit'],hypothesis=RULE['discovery'],alternatives=RULE['family'],criteria=RULE['family'],entrypoint_sha256=code,execution_args=['collect'],
        dataset=dict(id='vaw-explicit-state-and-colour',revision=REV,case_count=4,content_sha256=qa,questions_file_sha256=qa,split_manifest_sha256=digest(inputs),exposure=RULE['unit']),
        acquisition=dict(model_id='Adobe VAW physical object annotations (CPU)',model_snapshot=digest([REV,inputs]),tokenizer_sha256=digest([PAIRS,SINGLE,COLORS]),inputs_sha256=qa,questions_file_sha256=qa,entrypoint_sha256=code,code_sha256=code,environment_sha256=digest(runtime_identity()),seed=3178,precision='source labels and double-precision image means',generation=dict(script_args=['collect'],model_forward=False),capture=dict(layers=['source reference'],readouts=['object','non-colour state','photographic colour'],boundary='same annotated instance; group by original photo ID')),
        analysis=dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(RULE),selection=dict(rules=RULE,pairs=PAIRS,single=SINGLE,parts=PART,colors=COLORS,history=file_sha(OUT/'history.json')),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(protocol);save(OUT/'plan.json',protocol)
    print([(h['term'],h['total']) for h in hits],flush=True)

def collect():
    import os,shutil
    w=Path(os.environ['AI2050_TEST_WORK_DIR']);q=Path(os.environ['AI2050_TEST_QUESTIONS']);start=time.monotonic()
    def progress(step,n,total):
        elapsed=time.monotonic()-start
        print(f'{step} {n}/{total}, elapsed {elapsed:.1f}s, ETA {elapsed*(total-n)/max(1,n):.1f}s',flush=True)
    assert file_sha(q)==read(OUT/'plan.json')['dataset']['questions_file_sha256']
    inputs=[json.loads(l) for l in q.read_text('utf8').splitlines()]
    src={};id_counts=Counter();img_sets=defaultdict(set);schema=set()
    for j,v in enumerate(inputs,1):
        name=Path(v['file']).name
        f=(PRIOR if v['known_sha256'] else OUT)/name
        if not f.exists():
            checked_dir(OUT,225*2**20,operation='原作者状态标注')
            with urlopen(v['url'],timeout=45) as h:raw=h.read(100*2**20+1)
            assert len(raw)<=100*2**20 and isinstance(json.loads(raw),list)
            f.with_suffix('.part').write_bytes(raw);f.with_suffix('.part').replace(f)
        sha=file_sha(f);assert not v['known_sha256'] or sha==v['known_sha256']
        stage='train' if v['case_id'].startswith('train') else 'replica'
        population=read(f);id_counts.update(int(r['instance_id']) for r in population);img_sets[stage].update(int(r['image_id']) for r in population)
        for r in population:schema.update(r)
        src[v['case_id']]=dict(file=name,sha256=sha,rows=len(population),url=v['url'],reused=bool(v['known_sha256']))
        del population
        progress('source',j,4)
    overlap=img_sets['train']&img_sets['replica'];definitions=[(a+'/'+b,a,b) for a,b in PAIRS]+[(a+'/explicit-not',a,None) for a in SINGLE]
    frequency={t:dict(positive=0,negative=0,both=0) for t in sorted({v for _,a,b in definitions for v in (a,b) if v})}
    obs=defaultdict(lambda:defaultdict(lambda:np.zeros(len(COLORS))));records=[];counts=Counter();names=set();parts=Counter()
    banana=Counter()
    for j,v in enumerate(inputs,1):
        f=(PRIOR if v['known_sha256'] else OUT)/Path(v['file']).name;split=v['case_id'];stage='train' if split.startswith('train') else 'replica'
        for r in read(f):
            n=r['object_name'].strip().lower();iid=int(r['image_id']);idx=int(r['instance_id']);names.add(n)
            a=set(r['positive_attributes']);b=set(r['negative_attributes']);counts['instances']+=1
            for term in (a|b)&frequency.keys():
                z=frequency[term];z['positive']+=term in a;z['negative']+=term in b;z['both']+=term in a and term in b
            if n=='banana':
                banana['all']+=1
                for k in ('ripe','unripe'):
                    for label,fields in [('positive',a),('negative',b)]:
                        if k in fields:banana[k+'/'+label]+=1
            if len(n.split())>=2 and n.split()[-1] in PART:parts[n]+=1
            pos=hues(a,COLORS);neg=hues(b,COLORS);states={}
            for cond,left,right in definitions:
                if right:
                    if left in a and right not in a and left not in b:states[cond]=0
                    elif right in a and left not in a and right not in b:states[cond]=1
                elif (left in a)!=(left in b):states[cond]=int(left in b)
            if not states:continue
            reason='repeated instance ID' if id_counts[idx]!=1 else 'overlap train photograph' if stage=='replica' and iid in overlap else 'contradictory hue' if set(pos)&set(neg) else 'no explicit positive basic hue' if not pos else None
            counts[reason or 'state plus colour instances']+=1
            records.append(dict(case_id=str(idx),image=iid,name=n,split=split,states=states,positive_hues=pos,negative_hues=neg,missing=reason))
            if reason:continue
            for k,side in states.items():obs[(k,n,stage,side)][iid][pos]+=1/len(pos)
        progress('labels',j,4)
    def cell(k,n,stage,side):
        imgs=obs.get((k,n,stage,side),{})
        if not imgs:return dict(images=0,mode=None,share=0,lead=0,hues=[])
        arr=np.mean([p/p.sum() for p in imgs.values()],axis=0);order=np.argsort(-arr,kind='stable');i=int(order[0]);second=int(order[1])
        return dict(images=len(imgs),mode=COLORS[i] if arr[i]>arr[second] else None,share=float(arr[i]),lead=float(arr[i]-arr[second]),hues=[COLORS[j] for j in np.flatnonzero(arr)])
    idx,syn,_,_=taxonomy();by_word=defaultdict(set)
    for offset,(aliases,parents,_,instance) in syn.items():
        for alias in aliases:by_word[normalized(alias)].add(offset)
    vocabulary={normalized(n) for n in names}
    for n in names:
        for off in by_word.get(normalized(n),set()):vocabulary.update(normalized(a) for a in syn[off][0])
    old,_,history=exposure(vocabulary)
    # Include newborn and sealed materials after the earlier historical index.
    for root in (PRIOR.parent/'dual_name_identity_colour_v1/model',PRIOR.parent/'fresh_flower_names_v1/model'):
        for l in (root/'questions.jsonl').open(encoding='utf8'):
            v=json.loads(l);old.update(normalized(v.get(k,'')) for k in ('noun','name','taxon'))
    old.update(normalized(n) for n in read(PRIOR/'rankings.json')['models'])
    cells=[];stats={};fresh_groups=defaultdict(lambda:defaultdict(set))
    for condition,_,_ in definitions:
        values=Counter()
        for n in sorted({key[1] for key in obs if key[0]==condition}):
            panels={stage:[cell(condition,n,stage,i) for i in (0,1)] for stage in ('train','replica')}
            values['names_any']+=1;stable={};cap={}
            for stage,panel in panels.items():
                cap[stage]=all(c['images']>=(5 if stage=='train' else 3) for c in panel)
                stable[stage]=cap[stage] and all(c['mode'] and c['share']>=.60 and c['lead']>=.15 for c in panel) and panel[0]['mode']!=panel[1]['mode']
                if cap[stage]:values['capacity_'+stage]+=1
                if stable[stage]:values['differ_'+stage]+=1
            replicated=bool(all(stable.values()) and all(panels['train'][i]['mode']==panels['replica'][i]['mode'] for i in (0,1)))
            parent=None;lex=normalized(n);offsets=by_word.get(lex,set());aliases={lex}
            if len(offsets)==1:
                off=next(iter(offsets));als,parents,_,instance=syn[off];aliases.update(normalized(a) for a in als)
                if len(parents)==1 and not instance:parent=parents[0]
            fresh=bool(parent and not aliases&old and not any(c in lex for c in CUES if len(c)>=4))
            if replicated:
                values['replicated']+=1
                if fresh:fresh_groups[condition][int(digest(['state-family',parent])[:8],16)%2].add(parent)
            cells.append(dict(condition=condition,name=n,panels=panels,parent=parent,fresh=fresh,replicated=replicated))
        stats[condition]=dict(values)|dict(fresh_families=[len(fresh_groups[condition][i]) for i in (0,1)])
    write(w/'case_results.jsonl',records);write(w/'cells.jsonl',cells);save(w/'source.json',src);save(w/'frequencies.json',dict(states=frequency,part_name_candidates=dict(parts),field_names=sorted(schema)))
    run=read(w.parent.parent/'routine'/w.name/'review.json')['server_run_id']
    summary=dict(run=run,counts=dict(counts),source=src,names=len(names),train_images=len(img_sets['train']),replica_images=len(img_sets['replica']),overlap_images=len(overlap),banana=dict(banana),conditions=stats,exposure=history,gate=any(min(v['fresh_families'])>=12 for v in stats.values()),gpu_forwards=0)
    save(w/'conclusion.json',summary)
    shutil.copyfile(PRIOR/'LICENSE.md',w/'LICENSE.md');shutil.copyfile(OUT/'history.json',w/'history.json')
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=role,retention='important') for n,role in [('cells.jsonl','evidence'),('source.json','reproducibility'),('frequencies.json','evidence'),('LICENSE.md','reproducibility'),('history.json','reproducibility')]]))
    print('material gate',summary['gate'],counts,'replicated',[(k,v['replicated']) for k,v in stats.items() if v.get('replicated')],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='collect':collect()
