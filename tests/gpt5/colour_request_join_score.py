"""Evidence join on archived inputs, full answers, native fields and source identity."""
from collections import defaultdict, Counter
from hashlib import sha256
from itertools import combinations
import json
import re
import numpy as np
from colour_request_join import OUT,ROOT,read,save,write_lines,file_sha

def norm(x):return ' '.join(x.casefold().split())

def facts(path,discovery=False):
    with path.open(encoding='utf8') as stream:
        for line in stream:
            if discovery and '"stage":"discovery"' not in line and '"case_id":"discovery/' not in line:continue
            row=json.loads(line)
            if not discovery or row.get('stage')=='discovery' or row['case_id'].startswith('discovery/'):yield row

def val16(arr):return ((arr.astype(np.uint32)<<16).view(np.float32)).tolist()

def analyse():
    h=read(OUT/'history.json');p=read(OUT/'protocol.json');indices=p['analysis']['selection']['raw_indices']
    from transformers import AutoTokenizer
    from jersey_country import MODEL
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    assert file_sha(OUT/'history.json')==p['analysis']['selection']['history']
    assert all(file_sha(ROOT/'tests/gpt5'/n)==s for n,s in p['analysis']['selection']['deps'].items())
    def file(k,n):
        r=h['records'][k];path=ROOT/r['folder']/n;assert file_sha(path)==r['files'][n],(k,n);return path
    result=[];ident=defaultdict(dict);forks=defaultdict(dict);fields=['embed','before20','write20','after20','after39']
    matchrows=defaultdict(list)
    def register_identity(domain,key,name,group,color,ref):
        v=ident[domain].setdefault(key,dict(group=group,color=color,names={},refs=[]))
        assert v['color']==color,(domain,key,v['color'],color)
        v['names'].setdefault(norm(name),[]);v['refs'].append(ref)
        return v
    for k in ('3194','3195','3216','3496','3498'):
        plants=k in ('3496','3498');qs={q['case_id']:q for q in facts(file(k,'questions.jsonl'),plants)}
        rs={r['case_id']:r for r in facts(file(k,'case_results.jsonl'),plants)}
        if k=='3216':
            qualified=set()
            for source in read(file('3530','open-family-index.json'))['sources']['crystal_component_cross_v1']['examples']:qualified.add(source['case_id'])
            qs={n:q for n,q in qs.items() if n in qualified}
        if plants:
            qs={n:q for n,q in qs.items() if q['cohort']=='discovery' and q['stage']=='discovery'}
            filenames={rs[n]['position_field'] for n in qs}
        else:filenames=read(file(k,'native.json'))['files']
        for fn in filenames:
            with np.load(file(k,fn),allow_pickle=False) as a:
                ids=a['ids'].tolist()
                if not set(ids)&qs.keys():continue
                if plants:
                    hs=a['hs'];arrays={'embed':hs[:,0],'after20':hs[:,21],'after39':hs[:,40]}
                    poses=a['positions'];toks=a['token_ids']
                else:arrays={n:a[n] for n in fields}
                for i,n in enumerate(ids):
                    if n not in qs:continue
                    q=qs[n];r=rs[n];name=q['value'] if k=='3216' else q['noun'];frame=q['frame']
                    sites=q['landmarks'] if plants else q['sites']
                    tokens=[q['input_ids'][j] for j in sites]
                    if plants:assert poses[i].tolist()==sites and toks[i].tolist()==tokens
                    attr=q.get('attribute','color');span=q['entity_tokens'] if plants else q.get('span',[sites[1]])
                    if k=='3195':
                        full=r['budget']['32'];raw=full['output'];end=full['eos']
                    else:raw=r['output'];end=r['eos']
                    subject=q.get('id',q.get('taxon',q.get('obj')));rawids=r['generated_ids']
                    assert tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids'],(k,n,'input')
                    decoded=tok.decode(rawids[:-1] if end else rawids,skip_special_tokens=True)
                    assert decoded.strip()==raw.strip(),(k,n,'answer',repr(decoded),repr(raw))
                    colour=q.get('color',q.get('expected'))
                    if k=='3216':colour={'copper':'blue','cuo':'black'}[subject]
                    native={name:val16(arr[i][:,indices]) for name,arr in arrays.items()}
                    item=dict(case_id=k+'/'+n,source_id=n,run=h['records'][k]['run'],source=k,shard=fn,row=i,name=name,subject=subject,
                        family=q['family_id'],attr=attr,frame=frame,part=q.get('part','single intact crystal' if k=='3216' else 'object as named'),
                        sites=sites,tokens=tokens,input_ids=q['input_ids'],span=span,prompt=q['prompt'],answer=raw,generated_ids=rawids,eos=end,
                        reference=colour,raw=native,hit=(r.get('correct',r.get('hit')) if k!='3195' else None),
                        missing='这里只归档三个坐标，其他坐标可回查原分片。逐头因果效应未测。')
                    result.append(item)
                    if k in ('3194','3195'):
                        objpos=sites.index(span[-1])
                        pre={f:sha256(np.ascontiguousarray(v[i,objpos]).tobytes()).hexdigest() for f,v in arrays.items()}
                        item['name_state_sha256']=pre;forks[k,subject,frame][attr]=item
                    else:
                        dom='plant' if plants else 'copper';group=q.get('family','copper compounds')
                        ent=register_identity(dom,subject,name,group,colour,dict(phase=k,row=n,refs=q.get('refs',{'source':'parent crystal references'})))
                        ent['names'][norm(name)].append(item['case_id'])
            print('verified source',k,fn,flush=True)
    arms=[]
    for (k,sub,frame),v in forks.items():
        a,b=v['color'],v['shape'];ai=a['input_ids'];bi=b['input_ids'];assert len(ai)==len(bi)
        diff=[i for i,(x,y) in enumerate(zip(ai,bi)) if x!=y]
        assert len(diff)==1 and a['span']==b['span'] and max(a['span'])<diff[0] and a['sites']==b['sites']
        pos=diff[0];aa=a['name_state_sha256'];bb=b['name_state_sha256']
        rec=dict(phase=k,name=a['name'],subject=sub,frame=frame,case_ids=[a['case_id'],b['case_id']],name_end=max(a['span']),fork=pos,
              prefix_sha=digest_ids(ai[:pos]),tokens=[ai[pos],bi[pos]],pre_equal={f:aa[f]==bb[f] for f in aa},both_ended=a['eos'] and b['eos'])
        arms.append(rec);matchrows[norm(a['name'])].append(rec)
    # Do not equate a surface match with an adjudicated physical identity.
    for r in facts(file('3497','case_results.jsonl'),True):
        if not r['names'] or not all(isinstance(n,str) and n for n in r['names']) or len(set(r['names']))<2:continue
        for name in r['names']:
            domain='material:'+r['domain'];v=register_identity(domain,r['entity'],name,r['group'],r['expected'],dict(phase='3497',row=r['case_id'],limits=r['reasons']))
    for r in read(file('3200','alias-pairs.json'))['rows']:
        if not r['sense'] or not r['usable_alias']:continue
        for name in [r['name'],*r['usable_alias']]:
            register_identity('human-sense-candidate',r['sense'],name,r['group'],r['reference'],dict(phase='3200',row=r['name'],scope=r['scope']))
    byid={r['case_id']:r for r in result};units=[];partials=[]
    for d,items in ident.items():
        for key,v in items.items():
            names=v['names'];matched={name:[r['case_ids'] for r in matchrows[name]] for name in names if matchrows.get(name)}
            forms={name:{(byid[i]['source'],byid[i]['frame']):bool(byid[i]['eos'] and byid[i]['hit']) for i in ix} for name,ix in names.items()}
            complete=any(sum(all(form.get((k,f),False) for f in (0,1)) for form in forms.values())>=2 for k in ('3496','3498','3216'))
            unit=dict(source=d,entity=key,group=v['group'],reference=v['color'],names=names,refs=v['refs'],matched=matched,
                      both_names_correct_both_frames=complete,two_request_names=len(matched)>=2)
            units.append(unit)
            if matched or complete:partials.append(unit)
    # A strict causal candidate cannot exceed this liberal bound, which ignores
    # referent ambiguity and colour reliability and counts duplicate groups in its favour.
    joined=[u for u in units if u['two_request_names']]
    coarse=sum(a['group']==b['group'] and a['source']==b['source'] and a['reference']!=b['reference'] for a,b in combinations(joined,2))
    if coarse:
        save(OUT/'lexical-pairs-for-review.json',[(a['entity'],b['entity'],a['source']) for a,b in combinations(joined,2) if a['group']==b['group'] and a['source']==b['source'] and a['reference']!=b['reference']])
    assert len(byid)==len(result) and len(arms)==len(forks)
    write_lines(OUT/'case_results.jsonl',result);write_lines(OUT/'request-forks.jsonl',arms);write_lines(OUT/'identity-crosswalk.jsonl',units)
    s=dict(rows=len(result),phases=dict(Counter(r['source'] for r in result)),fork_pairs=len(arms),fork_identities=len({a['subject'] for a in arms}),
        ended_both=sum(a['both_ended'] for a in arms),name_equal_all=sum(all(a['pre_equal'].values()) for a in arms),
        per_source={d:dict(identities=len(items),both_names=sum(len(v['names'])>=2 for v in items.values()),
          one_surface=sum(bool(u['matched']) for u in units if u['source']==d),two_surfaces=sum(u['two_request_names'] for u in units if u['source']==d),
          both_names_correct=sum(u['both_names_correct_both_frames'] for u in units if u['source']==d)) for d,items in ident.items()},
        partials=[(u['source'],u['entity'],list(u['matched']),u['both_names_correct_both_frames']) for u in partials],
        pairs_upper_bound=coarse,threshold=24,review=dict(Counter(r['status'] for r in h['records'].values())),novel_holdout=0,new_model_runs=0,interventions=0)
    save(OUT/'conclusion.json',s);save(OUT/'validation.json',dict(parent_receipts=len(h['records']),position_checks=sum(len(r['sites']) for r in result),fork_cases=2*len(arms)))
    print(json.dumps({k:v for k,v in s.items() if k!='partials'},ensure_ascii=False),flush=True)

def digest_ids(ids):return sha256(np.asarray(ids,dtype='<i4').tobytes()).hexdigest()
