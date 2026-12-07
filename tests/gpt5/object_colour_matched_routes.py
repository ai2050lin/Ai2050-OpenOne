"""Pair same-category, exact-length unaided object prompts before inspecting native or output values."""
import json
from pathlib import Path
from urllib.parse import urlencode
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import combinations
from zipfile import ZipFile
import re
import shutil
import sys
import numpy as np
import networkx as nx
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer
import free_b38_alias_writers as native
from green_source_shape_technical import (CENTER,TOKEN_FILE,MDL,Client,Center,assert_closed,checked_dir,read,save,
    digest,file_sha,readback,validate_plan,write_questions,snapshot)
from white_source_shape_field_preflight import lines

HERE=Path(__file__).resolve().parent
BASE=HERE/'result'
OUT=BASE/'object_colour_matched_routes_v1'
ATLAS=BASE/'routine-work/run-8gjenu06'
SIB=BASE/'within_class_color_v1'
HUMAN=BASE/'two_frame_typical_v1'
PRIOR=BASE/'white_u5187_source_transfer_v2'
RUN='object-colour-matched-routes-v1'
METHOD='object-colour-matched-routes.v1'
COLORS='black blue brown gray green orange pink purple red white yellow'.split()
FRAMES=('Think of the ordinary appearance of the following object in everyday life. Object: {}. Its most typical color is',
        'Imagine seeing an ordinary example of the object named here: {}. Viewed in ordinary daylight, its usual color is')
RULE=dict(
    question='For native archived unaided, option-free prompts differing only in the noun, can previously frozen B26/H36 and B36 eight/B39 four units distinguish different reference colours beyond changing the question wording? No new forward and no intervention; never pool survey responses with photograph labels.',
    roster='Freeze solely on prompts, tokenizer geometry, external distributions and WordNet 3.0 before reading native fields or answers. CoDa and VG separate. All both-frame prompts must equal exact original templates and be free of overt colour words. Same whole question outside contiguous object span in BOTH frames, same span lengths in both frames. Unique physical noun lemma with exactly one ordinary direct hypernym and no instance edges. Strict CoDa monosemous noun; additional first sense of polysemous nouns only for descriptive coarse panels. VG is a labeled sense and must equal its WordNet lemma; exclude parents reserved in the older sibling-photo study. Unique literal name within source. Strong external reference has a unique mode >=.60, lead >=.15, and at least 25 distinct original images for VG. Photo colour is appearance in a sampled set, not typicality votes. Cross-source tier requires same unambiguous literal sense, same label and independent source type. No shape match by name only.',
    pairs='Four retrospective panels per applicable source: same immediate parent one disjoint pair per parent; broad WordNet lexicographer category maximal disjoint pairs; for CoDa also strict dual-source parent and broad pairs. Different modal colour required. Rank lexicographically by SHA256 of frozen ID pair. Maximal cardinality for broad strata using networkx maximum-cardinality matching, rank weights to break ties. Retain all broad/strict definitions and overlaps; never add counts across panels. No previously sealed derivative inputs. Reused historical questions are not new blind families.',
    readout='Actual unforced first token ID and complete decoded token, not full generation. Grouped logit differences use archived eleven score groups. Direct projections use the canonical single-token lowercase leading-space colour in each group. Project B26 H36 actual 128 pre-O channels via O and each frozen B36/B39 actual A via down onto final gamma*(unembedding rows), with no final RMS scale or later-layer correction. Report both arms, signed colour contrast of pair, dot product of contrast vectors across frames in each group, and same-object wording changes. Distinguish raw arithmetic, repeated object identity and observed final word. Archive all actual G/U/A and head channels for selected pairs. No substitute for missing B38/U5187, earlier positions, shape, random units or paired full-vocabulary acquisition.',
    gate='Primary physical mechanism threshold retains at least 64 fresh human-reference families and 24 independent same-geometry shape pairs, and 24 distinct paired parent classes for quantitative comparisons. For an old-material exploratory behavior check separately require 24 strict parent pairs and in EACH frame >=75% of pairs with both unrestricted first words matching the two references. Model-unit formal scoring/causal intervention blocked if primary material or behavior gate fails. Report descriptive direct signs only, count exact zero as unresolved; explain cases where word, aggregate logits or component writes disagree. No promotion of broad or photo-only results to model knowledge.')


def search():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    result={}
    for typ,q in [('method',METHOD),('q','同类等长'),('q','同类物名'),('q','十一色'),('q','无提示物名')]:
        x=cli.request('/runs?'+urlencode({typ:q,'limit':100}))
        result[q]=dict(total=x['total'],hits=[[r['id'],r['plan']['title']] for r in x['items']])
    result['parents']={}
    for folder in (ATLAS,SIB,HUMAN,PRIOR):
        loc=read(folder/'server-receipt.json')
        try:
            record=cli.request('/runs/'+loc['run_id']+'/receipt?verify=true')
            assert record['readback_verified'] and record['receipt_sha256']==loc['receipt_sha256']
            state='current_verified'
        except RuntimeError as exc:
            if 'archive HTTP 404 at ' not in str(exc):raise
            state='historical_receipt_current_404'
        result['parents'][folder.name]=dict(id=loc['run_id'],receipt=loc['receipt_sha256'],state=state)
    if not (OUT/'centre-search.json').exists():save(OUT/'centre-search.json',result)
    print({k:v['total'] for k,v in result.items() if k!='parents'},result['parents'],flush=True)


if __name__=='__main__' and sys.argv[1]=='search':
    checked_dir(OUT,160*2**20,operation='同类等长色对查重')
    search()


def register():
    client=Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(Center(CENTER,TOKEN_FILE))
    verify=native.branch.old.base.parent
    parent=verify(client,ATLAS,['questions.jsonl','protocol.json','case_results.jsonl','native.npz','photo-classes.jsonl','test.py'])
    old=read(SIB/'server-receipt.json');old_hashes={f['name']:f['sha256'] for f in old['artifacts']}
    aux={n:file_sha(SIB/n) for n in ('wordnet.zip','wordnet-license.txt','matching-before-outcomes.json')}
    assert all(old_hashes[n]==h for n,h in aux.items())
    last=verify(client,PRIOR,['conclusion.json','protocol.json'])
    plan=read(ATLAS/'protocol.json')
    assert snapshot(MDL)==plan['acquisition']['model_snapshot'] and file_sha(MDL/'tokenizer.json')==plan['acquisition']['tokenizer_sha256']
    mod=Path(__file__);view=mod.with_suffix('.html')
    code={p.name:file_sha(p) for p in (mod,view,Path(native.branch.old.base.organ.__file__))}
    spec=dict(rules=RULE,lineage=[parent,last],code=code,auxiliary_historical_sha=aux,budget_gpu_seconds=0)
    plan.update(title='无选项同类等长异色物对的容量、自然首词与三个部件的原生写入',
        objective=RULE['question'],principle=RULE['readout'],hypothesis='Changing object identity within one noun class produces repeatable colour-conditioned native writes and actual word differences.',
        alternatives='Wording, broad category priors, particular photos or lexical identity can produce response differences without retrieving a typical colour.',
        criteria=RULE['gate'],analysis=dict(method_version=METHOD,selection=spec,code_sha256=digest(code),scoring_sha256=digest(RULE),
            required_artifact_roles=['questions','case_results','results','log','protocol','script','reproducibility']))
    validate_plan(plan)
    if not (OUT/'registration.json').exists():
        assert read(OUT/'centre-search.json')[METHOD]['total']==0 and not client.request('/runs?method='+METHOD+'&limit=1')['total']
        pf=client.preflight(plan)
        assert any(m['run_id']==parent['run'] and 'same_acquisition_key' in m['reasons'] for m in pf['matches'])
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',pf)
        save(OUT/'registration.json',client.start(pf,RUN,'analysis_only','将固定头和单元的写入与同类等长异色物对、同物换式配齐，检查双来源材料及行为门。',parent['run']))
    assert digest(plan)==digest(read(OUT/'protocol.json'))


def taxonomy():
    names={};entries={}
    with ZipFile(SIB/'wordnet.zip') as z:
        for line in z.read('wordnet/index.noun').decode('ascii').splitlines():
            if line.startswith(' ') or not line:continue
            w=line.split();names[w[0]]=w[-int(w[2]):]
        for line in z.read('wordnet/data.noun').decode('ascii').splitlines():
            if line.startswith(' ') or not line:continue
            body,gloss=line.split('|',1);w=body.split();count=int(w[3],16);j=4+count*2
            pointers=[w[j+1+i*4:j+5+i*4] for i in range(int(w[j]))]
            entries[w[0]]=dict(category=w[1],lemmas=w[4:j:2],parents=[t[1] for t in pointers if t[0]=='@' and t[2:] == ['n','0000']],
                               instance=any(t[0]=='@i' for t in pointers),definition=gloss.strip())
    return names,entries


def make_material():
    names,entries=taxonomy()
    old=read(SIB/'matching-before-outcomes.json')
    reserved={old['available'][p['a']]['parent_offset'] for p in old['pairs'] if p['stage']=='reserve'}
    photos={r['id']:r for r in lines(ATLAS/'photo-classes.jsonl')}
    rows=lines(ATLAS/'questions.jsonl')
    families=defaultdict(list)
    for q in rows:families[q['source'],q['id']].append(q)
    counts=Counter((s,v[0]['noun'].lower()) for (s,_),v in families.items())
    items=[];excluded=[];geometry={};sources=defaultdict(list)
    for (src,sid),questions in sorted(families.items()):
        qs=sorted(questions,key=lambda q:q['frame']);assert [q['frame'] for q in qs]==[0,1]
        noun=qs[0]['noun'];lemma=noun.lower().replace(' ','_')
        why=[];offsets=names.get(lemma,[]);off=None
        if src=='CoDa' and offsets:off=offsets[0]
        if src=='VG':
            key,_,idx=sid.rsplit('.',2)
            if 1<=int(idx)<=len(names.get(key,[])):off=names[key][int(idx)-1]
        ent=entries.get(off)
        if not ent or lemma not in ent['lemmas'] or ent['instance'] or len(ent['parents'])!=1:why.append('sense_or_parent')
        if counts[src,noun.lower()]!=1:why.append('nonunique_name')
        if any(set(re.findall('[a-z]+',q['prompt'].lower())) & set(COLORS+['grey','golden','silver','scarlet','crimson','violet']) for q in qs):
            why.append('colour_in_prompt')
        if any(q['prompt']!=FRAMES[i].format(noun) or q['span']!=list(range(q['span'][0],q['span'][-1]+1)) for i,q in enumerate(qs)):why.append('geometry')
        a=np.array(qs[0]['label']);assert np.array_equal(a,qs[1]['label'])
        cs=np.argsort(-a,kind='stable')
        if a[cs[0]]<.60 or a[cs[0]]-a[cs[1]]<.15:why.append('reference_strength')
        if src=='VG' and photos[sid]['images']<25:why.append('image_support')
        if src=='VG' and ent and set(ent['parents'])&reserved:why.append('older_reserved_parent')
        if why:
            excluded.append(dict(source=src,id=sid,noun=noun,reasons=why));continue
        key=src+'|'+sid
        geo=tuple((tuple(q['input_ids'][:q['span'][0]]),tuple(q['input_ids'][q['span'][-1]+1:]),len(q['span'])) for q in qs)
        geometry[key]=geo
        item=dict(key=key,id=sid,source=src,noun=noun,offset=off,parent=ent['parents'][0],category=ent['category'],
                  definition=ent['definition'],parent_name=entries[ent['parents'][0]]['lemmas'][0],word_senses=len(offsets),
                  colour=COLORS[cs[0]],support=float(a[cs[0]]),lead=float(a[cs[0]]-a[cs[1]]),geometry=digest(geo),
                  ids=[q['case_id'] for q in qs],images=photos[sid]['images'] if src=='VG' else None)
        items.append(item);sources[src].append(item)
    vg={(x['noun'].lower(),x['offset'],x['colour']):x for x in sources['VG']}
    for x in items:
        other=vg.get((x['noun'].lower(),x['offset'],x['colour'])) if x['source']=='CoDa' and x['word_senses']==1 else None
        x['corroborating_vg']=other['key'] if other else None
    panels={}
    for name,pool,field in [('human_parent',[x for x in sources['CoDa'] if x['word_senses']==1],'parent'),
        ('human_broad',sources['CoDa'],'category'),('photo_parent',sources['VG'],'parent'),('photo_broad',sources['VG'],'category'),
        ('two_sources_parent',[x for x in sources['CoDa'] if x['corroborating_vg']],'parent'),
        ('two_sources_broad',[x for x in sources['CoDa'] if x['corroborating_vg']],'category')]:
        strata=defaultdict(list);edges=defaultdict(list)
        for x in pool:strata[x[field],geometry[x['key']]].append(x)
        for (cat,_),members in strata.items():
            for x,y in combinations(members,2):
                if x['colour']==y['colour'] or x['offset']==y['offset']:continue
                key=tuple(sorted((x['key'],y['key'])))
                edges[cat].append(key)
        selected=[]
        for cat,pairs in sorted(edges.items()):
            pairs.sort(key=lambda pair:(sha256('|'.join(pair).encode()).hexdigest(),pair))
            if field=='parent':selected.append(pairs[0]);continue
            graph=nx.Graph()
            for rank,(a,b) in enumerate(pairs):graph.add_edge(a,b,weight=len(pairs)-rank)
            selected.extend(sorted(tuple(sorted(edge)) for edge in nx.max_weight_matching(graph,maxcardinality=True)))
        assert len({x for p in selected for x in p})==2*len(selected)
        panels[name]=dict(candidates=len(pool),eligible_edges=sum(map(len,edges.values())),pairs=selected)
    frozen=dict(items=items,panels=panels,excluded=excluded,reserved_photo_parents=sorted(reserved),new_families=0,aligned_shape_pairs=0)
    if (OUT/'material-freeze.json').exists():assert digest(frozen)==digest(read(OUT/'material-freeze.json'))
    save(OUT/'material-freeze.json',frozen)
    return frozen,rows


def compute():
    frozen,qs=make_material()
    items={x['key']:x for x in frozen['items']}
    byid={r['case_id']:r for r in qs}
    raw={r['case_id']:r for r in lines(ATLAS/'case_results.jsonl')}
    assert set(raw)==set(byid)
    cfg=read(ATLAS/'protocol.json')['analysis']['selection']
    tok=Tokenizer.from_file(str(MDL/'tokenizer.json'))
    cols=[tok.encode(' '+c,add_special_tokens=False).ids for c in COLORS]
    assert cfg['colors']==COLORS and all(len(a)==1 and a[0] in b for a,b in zip(cols,cfg['choices']))
    mat=native.branch.old.base.organ.matrix
    axis=mat('lm_head.weight',[x[0] for x in cols])*mat('model.norm.weight')
    hid=cfg['head'][1]
    # Read the original down columns / O channels, with the exact archived order.
    def selected_projection(name,indices):
        from c022_bounded_bf16_reader import bf16_range
        index=read(MDL/'model.safetensors.index.json')['weight_map']
        path=MDL/index[name];shape,offset=bf16_range(path,name)
        packed=np.memmap(path,dtype='<u2',mode='r',offset=offset,shape=shape)
        return native.branch.old.base.organ.unpack(packed[:,indices]).T@axis.T
    blocks=('head','b36','b39')
    units={b:cfg['units'][b[1:]] for b in blocks[1:]}
    weights=dict(head=selected_projection('model.layers.26.self_attn.o_proj.weight',list(range(hid*128,(hid+1)*128))))
    for b in blocks[1:]:
        weights[b]=selected_projection('model.layers.'+b[1:]+'.mlp.down_proj.weight',units[b])
    np.savez_compressed(OUT/'projection-coefficients.npz',**weights,colour_ids=np.array(cols))
    with np.load(ATLAS/'native.npz',allow_pickle=False) as z:
        ids=z['case_ids'].tolist();idx={c:i for i,c in enumerate(ids)}
        vals={b:z[k].astype(float) for b,k in zip(blocks,('head128','gua36','gua39'))}
    assert set(ids)==set(raw) and all(raw[c]['native_row']==idx[c] for c in ids)
    assert all(np.isfinite(a).all() for a in vals.values())
    panels=frozen['panels']
    used=sorted({id for p in panels.values() for edge in p['pairs'] for id in edge})
    native_rows={}
    for key in used:
        item=items[key]
        for cid in item['ids']:
            r=raw[cid];q=byid[cid];j=idx[cid]
            assert r['input']==q['prompt'] and r['top'] is not None and tok.decode([r['top']])==r['output']
            vectors={b:(vals[b][j] if b=='head' else vals[b][j,:,-1]) for b in blocks}
            native_rows[cid]=dict(id=cid,prompt=q['prompt'],span=q['span'],answer_position=len(q['input_ids'])-1,token_id=q['input_ids'][-1],
                top=r['top'],word=r['output'],scores=r['scores'],native={b:vals[b][j].tolist() for b in blocks},
                projections={b:(v@weights[b]).tolist() for b,v in vectors.items()})
    results=[];reports={}
    for panel,info in panels.items():
        records=[]
        for a,b in info['pairs']:
            ia,ib=items[a],items[b];ca,cb=[COLORS.index(x['colour']) for x in (ia,ib)]
            measure=lambda v:v[ca]-v[cb]
            arms=[[native_rows[c] for c in x['ids']] for x in (ia,ib)]
            pair=dict(panel=panel,keys=[a,b],nouns=[ia['noun'],ib['noun']],refs=[COLORS[ca],COLORS[cb]],
                      ids=[ia['ids'],ib['ids']],frames=[],stable={})
            for fr in (0,1):
                x,y=[v[fr] for v in arms]
                words=[x['word'].strip().lower(),y['word'].strip().lower()]
                words=['gray' if w=='grey' else w for w in words]
                actual=float(measure(x['scores'])-measure(y['scores']))
                direct={b:float(measure(x['projections'][b])-measure(y['projections'][b])) for b in blocks}
                pair['frames'].append(dict(first=words,both=words==pair['refs'],score_contrast=actual,direct=direct))
            for block in blocks:
                vectors=np.asarray([[c['native'][block] for c in v] for v in arms])
                if block!='head':vectors=vectors[:,:,:,-1]
                delta=vectors[0]-vectors[1]
                pair['stable'][block]=dict(dot=float(delta[0]@delta[1]),object_rms=np.sqrt(np.mean(delta**2,axis=1)).tolist(),
                                           wording_rms=np.sqrt(np.mean((vectors[:,1]-vectors[:,0])**2,axis=1)).tolist())
            records.append(pair)
        n=len(records)
        summary=[]
        for i in (0,1):
            obs=[v['frames'][i] for v in records]
            summary.append(dict(both=sum(x['both'] for x in obs),different_words=sum(x['first'][0]!=x['first'][1] for x in obs),
                model_positive=sum(x['score_contrast']>0 for x in obs),
                signs={block:dict(agrees_with_model=sum(x['score_contrast']*x['direct'][block]>0 for x in obs),
                                  agrees_with_reference=sum(x['direct'][block]>0 for x in obs),
                                  ties=sum(x['direct'][block]==0 for x in obs)) for block in blocks}))
        reports[panel]=dict(n=n,counts=summary,repeat_identity={b:sum(r['stable'][b]['dot']>0 for r in records) for b in blocks},
                            behaviour_passed=panel.endswith('_parent') and n>=24 and all(s['both']>=.75*n for s in summary))
        results.extend(records)
    report=dict(panels=reports,available_objects=len(items),fresh_human_families=0,aligned_shape_pairs=0,formal_score=None,intervention=False,
                missing='Historical objects only; no new human families or same-question shape conditions. B38/U5187 absent, no matched random units. No prospective or causal attribution.',gpu_seconds=0)
    save(OUT/'conclusion.json',report)
    write_questions(OUT/'case_results.jsonl',results)
    write_questions(OUT/'questions.jsonl',[byid[c] for c in sorted(native_rows)])
    write_questions(OUT/'native-values.jsonl',list(native_rows.values()))
    script=Path(__file__)
    lib=HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    template=script.with_suffix('.html').read_text(encoding='utf8').replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    data=dict(pairs=results,raw=native_rows,units=units,panels=list(reports))
    (OUT/'pairs-3d.html').write_text(template.replace('__DATA__',json.dumps(data,ensure_ascii=False,allow_nan=False).replace('</','<\\/')),encoding='utf8')
    (OUT/'runtime.log').write_text(f'CPU; froze geometry and external labels before opening model fields. {len(results)} panel entries; {len(native_rows)} distinct original prompts. No prospective gate passed.\n',encoding='utf8')
    print({k:(v['n'],[x['both'] for x in v['counts']]) for k,v in reports.items()},flush=True)


def archive():
    assert read(OUT/'browser-check.json')['errors']==[]
    files={'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','protocol.json':'protocol',
           'native-values.jsonl':'native_field','projection-coefficients.npz':'reproducibility','material-freeze.json':'reproducibility',
           'pairs-3d.html':'derived','runtime.log':'log','preflight.json':'reproducibility','registration.json':'reproducibility',
           'centre-search.json':'reproducibility','browser-check.json':'reproducibility'}
    mod=Path(__file__)
    for p,role in [(mod,'script'),(mod.with_suffix('.html'),'reproducibility'),(SIB/'wordnet.zip','reproducibility'),
                   (SIB/'wordnet-license.txt','reproducibility'),(SIB/'matching-before-outcomes.json','reproducibility')]:
        shutil.copyfile(p,OUT/p.name);files[p.name]=role
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items()]))
    cli=Client(CENTER,token_file=TOKEN_FILE)
    receipt=cli.submit(RUN,OUT/'archive-files.json','completed','按原词义、同类等长与独立参照配对，保存两式自由首词和真实原生值，明确确认门与缺测。')
    readback(Center(CENTER,TOKEN_FILE),OUT,RUN,receipt)
    print('Verified',len(receipt['artifacts']),flush=True)


if __name__=='__main__' and sys.argv[1]!='search':
    checked_dir(OUT,160*2**20,operation='同类异色材料与原值对照')
    if sys.argv[1]=='compute':
        register()
        with threadpool_limits(limits=4):compute()
    elif sys.argv[1]=='archive':archive()
    else:raise ValueError(sys.argv[1])
