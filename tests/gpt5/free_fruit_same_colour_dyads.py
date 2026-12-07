"""Capacity and pre-query evidence in disjoint naturally same-colour fruit answers."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import shutil

import networkx as nx
import numpy as np
from scipy.stats import binomtest
from tokenizers import Tokenizer

import free_organ_same_answer_validity as organ
from green_source_shape_technical import CENTER,MDL,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,file_sha,read,readback,save,validate_plan,write_questions
from white_source_shape_field_preflight import lines


HERE=organ.HERE
OUT=HERE/'result/free_fruit_same_colour_dyads_v1'
RUN='free-fruit-same-colour-dyads-v1'
METHOD='free-fruit-same-colour-dyads.v1'
SIGNAL=HERE/'result/plant_fruit_name_signal_v1'
RULE=('Fruit only. Deduplicate the 48 genera in both previous runs by exact prompt token list, species, answers, '
      'actual first token and full generated sequence. Add the other 48 disjoint opened genera. Identify maximum '
      'genus-disjoint pairs receiving byte-identical valid complete colours with the same generated tokens through EOS, '
      'one inside and one outside the documented reference set. Fixed mode/frame, same botanical family and aligned '
      'name token length. For the strict primary also match word count and reference-set cardinality (old same-red '
      'controls). Keep all eleven colour categories and both frames. Maximum matching on edges for which both genus '
      'endpoints are eligible; lexicographically smaller ordered edges take priority among equal maximum cardinalities '
      '(no score-based selection). Compute each cohort separately, and combined as exploratory. For two-frame-stable '
      'pairs require same two genera, same answer, same reference orientation and strict matching in both frames. '
      'Inventory extra held 22 genera without archived pre-query readout separately, never count overlapping '
      'records as new. Reject any prompt with palette colour in the displayed name or explicit option/colour in text. '
      'For each fruit name compute score(c)-logsumexp(other ten) at hs[32], name last token, before seeing the organ '
      'slot, and compare with actual first-step evidence. Record hs[32] before name as causal negative and hs[0] on '
      'name last token as lexical control. Use displayed genus order only, never labels in the score. '
      'Separate capacity from evidence. In each original held-48 panel require >=12 strict disjoint pairs and >=3 hues '
      'before inferential testing. Then require >=70% correct, >=.10 gain vs chance and embedding, both paired exact '
      'non-tie signs p*8<=.05. Need all four panels and >=12 same-direction material pairs per naming mode repeating '
      'over both frames before nomination. Insufficient panels yield descriptive rows only. No neuron or causal '
      'claim, no new GPU or held-out approval. Supply deficient cells by exact missing partner and full native inputs.')


def source(cli):
    loc=read(SIGNAL/'run-location.json')
    work=Path(read(Path(loc['record'])/'review.json')['scratch'])
    a=cli.request('/runs/'+loc['run_id']+'/receipt?verify=true')
    assert a['readback_verified'] and a['receipt_sha256']==read(SIGNAL/'readback.json')['receipt_sha256']
    hashes={i['name']:i['sha256'] for i in a['artifacts']}
    needed=['material.json','questions.jsonl','case_results.jsonl','protocol.json','site-colour-readouts.npz','same-red.json']
    for n in needed:assert hashes[n]==file_sha(work/n)
    b=cli.request('/runs/'+organ.RUN+'/receipt?verify=true')
    assert b['readback_verified'] and b['receipt_sha256']==read(organ.OUT/'readback.json')['receipt_sha256']
    h={i['name']:i['sha256'] for i in b['artifacts']}
    assert all(h[n]==file_sha(organ.OUT/n) for n in ('questions.jsonl','same-organ-capacity.json'))
    plan=read(work/'protocol.json')
    assert plan['acquisition']['model_snapshot']==read(organ.OUT/'protocol.json')['acquisition']['model_snapshot']
    spec=dict(rule=RULE,parents=[a['receipt_sha256'],b['receipt_sha256']],sources={n:hashes[n] for n in needed},
              palette=plan['analysis']['selection']['choices'],held=['held'],freeze_layers=[0,32],boundary='hs[k] has passed k transformer blocks',
              template=file_sha(HERE/'free_fruit_dyad_replay.html'),measurement=file_sha(Path(organ.__file__)))
    plan.update(title='无选项果色回答逐科、逐色词配对，查同一对能否跨问法维持与物名读数是否领先',
                principle='Disjoint genus matching with explicit identity, reference, lexical and source-readout controls.',
                hypothesis='Before an organ is named the species state distinguishes matched correct versus incorrect free colour answers.',
                alternatives='Organ priors, lexical form, reference list size, answer confidence without grounded recall.',
                objective=RULE,criteria=RULE,analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(spec),
                code_sha256=file_sha(Path(__file__)),required_artifact_roles=['questions','protocol','results','case_results','log','script','reproducibility']))
    if not (OUT/'registration.json').exists():
        assert read(OUT/'centre-search.json')[METHOD]['total']==0 and not cli.request('/runs?method='+METHOD+'&limit=1')['total']
        validate_plan(plan);pf=cli.preflight(plan)
        assert any(r['run_id']==loc['run_id'] and 'same_acquisition_key' in r['reasons'] for r in pf['matches'])
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',pf)
        save(OUT/'registration.json',cli.start(pf,RUN,'analysis_only','复用同属重复采集，严格匹配同科异属、名称长度和参照数，检验跨句式对照容量。',loc['run_id']))
    assert read(OUT/'protocol.json')['analysis']==plan['analysis']
    return work


def prepare(work):
    old={(r['genus'],r['mode'],r['frame']):r for r in lines(organ.OUT/'questions.jsonl') if r['part']=='fruit' and r['cohort']=='new'}
    qa=lines(work/'questions.jsonl')
    actual={r['case_id']:r for r in lines(work/'case_results.jsonl')}
    material=read(work/'material.json')
    species={r['genus']:r for s in ('fit','held') for r in material[s]}
    lookup={};duplicates=0
    tok=Tokenizer.from_file(str(MDL/'tokenizer.json'))
    assert file_sha(MDL/'tokenizer.json')==read(work/'protocol.json')['acquisition']['tokenizer_sha256']
    with np.load(work/'site-colour-readouts.npz',allow_pickle=False) as z:
        assert z['ids'].tolist()==[r['case_id'] for r in qa]
        scores=z['scores'];assert scores.shape==(384,41,3,11)
    for i,q in enumerate(qa):
        r=actual[q['case_id']];g=q['family_id'];spec=species[g]
        assert spec['gbif']==q['gbif'] and spec['family']==q['botanical_family'] and set(q['answers'])==set(spec['colors']['fruit'])
        assert q['part']=='fruit' and q['actual_input'].count(q['prompt'])==1
        enc=tok.encode(q['actual_input'],add_special_tokens=False)
        assert enc.ids==q['input_ids']
        a=q['actual_input'].index('\nPlant: ')+len('\nPlant: ')
        assert q['actual_input'][a:a+len(q['display'])]==q['display']
        span=[j for j,(lo,hi) in enumerate(enc.offsets) if lo<a+len(q['display']) and hi>a]
        assert q['span']==span and q['sites']==[span[0]-1,span[-1],len(enc.ids)-1]
        key=(g,q['mode'],q['frame'])
        if key in old:
            before=old[key]
            assert (q['input_ids'],q['gbif'],q['answers'],r['generated'],r['first'],r['output'])==(before['input_ids'],before['gbif'],before['refs'],before['generated'],before['first'],before['answer'])
            assert q['cohort']=='fit';duplicates+=1
        else:assert q['cohort']=='held'
        t=q['prompt'].replace(q['display'],'<plant>',1)
        explicit=any(w in q['display'].lower() or organ.re.search(r'\b'+w+r'\b',t,organ.re.I) for w in organ.HUES)
        assert len(r['scores'])==11 and r['answers']==q['answers']
        word=r['output'].strip().lower().replace('grey','gray')
        ok=bool(r['eos'] and r['valid'] and word in organ.COLORS and not explicit)
        evidence={}
        if ok:
            c=organ.COLORS.index(word)
            evidence={k:organ.evidence(v,c) for k,v in [('before',scores[i,32,0]),('embedding',scores[i,0,1]),
                      ('name',scores[i,32,1]),('answer',scores[i,32,2]),('final',r['scores'])]}
        lookup[key]=dict(case_id=q['case_id'],genus=g,mode=q['mode'],frame=q['frame'],cohort=q['cohort'],display=q['display'],
            word=word,answer=r['output'],generated=r['generated'],listed=word in q['answers'],valid=ok,explicit_colour=explicit,
            family=q['botanical_family'],length=len(span),words=len(q['display'].split()),refs=q['answers'],evidence=evidence,
            prompt=q['prompt'],input_ids=q['input_ids'],sites=q['sites'],source=q['source'],gbif=q['gbif'])
    assert duplicates==192 and len(lookup)==384 and len(species)==96
    template={q['prompt'].replace(q['display'],'<plant>',1) for q in old.values()}
    assert len(template)==2 and all(q['prompt'].replace(q['display'],'<plant>',1) in template for q in lookup.values())
    return lookup


def edges(items,level):
    out={}
    for i,a in enumerate(items):
        for b in items[i+1:]:
            if not (a['valid'] and b['valid'] and a['family']==b['family'] and a['length']==b['length'] and a['generated']==b['generated']
                    and a['answer']==b['answer'] and a['listed']!=b['listed']):continue
            if level=='strict' and (a['words']!=b['words'] or len(a['refs'])!=len(b['refs'])):continue
            pair=sorted((a,b),key=lambda r:r['genus'])
            out[tuple(r['genus'] for r in pair)]=pair
    return out


def match(edge_map):
    graph=nx.Graph()
    for i,key in enumerate(sorted(edge_map)):
        graph.add_edge(*key,weight=1<<(len(edge_map)-i))
    return sorted(tuple(sorted(p)) for p in nx.max_weight_matching(graph,maxcardinality=True))


def rates(records):
    n=len(records)
    out={'n':n,'hues':dict(Counter(p['rows'][0]['word'] for p in records))}
    raw={k:[organ.acc(p['diff'][k],p['second_true']) for p in records] for k in ('before','embedding','name','answer','final')}
    out['accuracies']={k:float(np.mean(v)) if n else None for k,v in raw.items()}
    # With identical pre-name tokens, every pre-name readout must tie.
    assert all(p['diff']['before']==0 for p in records)
    enough=n>=12 and len(out['hues'])>=3
    out.update(capacity=enough,tests={},passed=False)
    if enough:
        out['tests']={k:organ.compare(raw['name'],base,8) for k,base in [('chance',[.5]*n),('embedding',raw['embedding'])]}
        out['passed']=bool(out['accuracies']['name']>=.7 and all(v['passed'] for v in out['tests'].values()))
    return out


def analyze(lookup):
    panels={};stable={};allrows=[];gaps={}
    for cohort in ('fit','held','pooled'):
        for mode in ('common','latin'):
            maps=[]
            for frame in (0,1):
                key=f'{cohort}/{mode}/{frame}'
                items=[q for q in lookup.values() if q['mode']==mode and q['frame']==frame and (cohort=='pooled' or q['cohort']==cohort)]
                loose=edges(items,'length');strict=edges(items,'strict');maps.append(strict)
                used=match(strict)
                records=[]
                for pair in used:
                    a,b=strict[pair]
                    diff={k:b['evidence'][k]-a['evidence'][k] for k in a['evidence']}
                    records.append(dict(panel=key,genera=pair,rows=[a,b],second_true=b['listed'],diff=diff))
                allrows.extend(records)
                panels[key]=dict(loose_max=len(match(loose)),edges=len(strict),**rates(records))
                seen={q for pair in strict for q in pair}
                counts=Counter((q['family'],q['length'],q['words'],len(q['refs']),q['word'],q['listed']) for q in items if q['valid'] and q['genus'] not in seen)
                gaps[key]=[dict(family=c[0],name_tokens=c[1],name_words=c[2],reference_size=c[3],actual_word=c[4],
                                existing_answer_listed=c[5],missing_counterpart_must_list=not c[5],unmatched_genera=n) for c,n in sorted(counts.items(),key=lambda t:(-t[1],t[0]))]
            recurring={p:v for p,v in maps[0].items() if p in maps[1] and
                       all((a['generated'],a['listed'])==(b['generated'],b['listed']) for a,b in zip(v,maps[1][p],strict=True))}
            stable[cohort+'/'+mode]=dict(edges=len(recurring),disjoint_max=len(match(recurring)),pairs=match(recurring))
    prior=read(organ.OUT/'same-organ-capacity.json')
    assert all(panels[f'fit/{m}/{f}']['loose_max']==prior[f'new/{m}/{f}/fruit']['also_botanical_family']['maximum_disjoint'] for m in ('common','latin') for f in (0,1))
    groups=defaultdict(set)
    for k,r in lookup.items():groups[r['cohort']].add(k[0])
    extra={r['genus'] for r in lines(organ.OUT/'questions.jsonl') if r['cohort']=='held'}
    assert len(extra)==22 and not extra.intersection(set.union(*groups.values()))
    extra_capacity={k:v['also_botanical_family']['maximum_disjoint'] for k,v in prior.items() if k.startswith('held/') and k.endswith('/fruit')}
    return allrows,gaps,dict(panels=panels,both_frames=stable,gpu_seconds=0,unique_field_genera=96,original_duplicate_rows=192,
                              extra_without_this_readout=extra_capacity,passed=all(v['passed'] for k,v in panels.items() if k.startswith('held/'))
                              and all(v['disjoint_max']>=12 for k,v in stable.items() if k.startswith('held/')))


def main():
    checked_dir(OUT,96*2**20,operation='无提示果色逐属严格配对')
    cli,c=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE);assert_closed(c)
    if (OUT/'server-receipt.json').exists():readback(c,OUT,RUN,read(OUT/'server-receipt.json'));return
    work=source(cli);lookup=prepare(work);rows,gaps,summary=analyze(lookup)
    write_questions(OUT/'questions.jsonl',lookup.values());write_questions(OUT/'case_results.jsonl',rows)
    save(OUT/'partner-gaps.json',gaps);save(OUT/'conclusion.json',summary)
    html=(HERE/'free_fruit_dyad_replay.html').read_text(encoding='utf8')
    lib=HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    payload=json.dumps(rows,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    (OUT/'dyad-3d.html').write_text(html.replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8')).replace('__DATA__',payload),encoding='utf8')
    (OUT/'runtime.log').write_text('Aligned all 384 inputs and verified 192 already recorded complete outputs, strict match identity and negative-control values. CPU only.\n',encoding='utf8')
    files={'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','protocol.json':'protocol','runtime.log':'log',
           'centre-search.json':'reproducibility','registration.json':'reproducibility','preflight.json':'reproducibility','partner-gaps.json':'reproducibility','dyad-3d.html':'derived'}
    for p in (Path(__file__),Path(organ.__file__),HERE/'free_fruit_dyad_replay.html'):
        shutil.copyfile(p,OUT/p.name);files[p.name]='script' if p.suffix=='.py' else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items()]))
    rec=cli.submit(RUN,OUT/'archive-files.json','completed','无选项果色严格对照、同对跨问法容量与逐题读数。')
    readback(c,OUT,RUN,rec);print('Verified',len(rec['artifacts']),flush=True)


if __name__=='__main__':main()
