"""Join measured missing partners to the existing, independently sourced unscreened-by-model fruit directory."""
from collections import defaultdict
from pathlib import Path
import shutil
from urllib.parse import urlencode

from tokenizers import Tokenizer

import free_fruit_same_colour_dyads as paired
import fruit_directory_completion as catalogue
from green_source_shape_technical import CENTER,MDL,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,file_sha,read,readback,save,validate_plan,write_questions
from white_source_shape_field_preflight import lines


HERE=paired.HERE
OUT=HERE/'result/free_fruit_unmeasured_partners_v1'
RUN='free-fruit-unmeasured-partners-v1'
METHOD='free-fruit-unmeasured-partners.v1'
BODY=HERE/'result/fruit_pair_visible_part_audit_v1'
RULE=('Material-only. Use the previous 308 vetted directory rows with the prior genus-exposure exclusions, additionally '
      'exclude every genus in the two newly audited free-answer records and retain prior visible-fruit/appendage '
      'warnings. Target only the separate 48 held genera with aligned name fields. An anchor must produce identical '
      'complete valid colour in both frames for each demanded name mode. A prospective different genus must have the '
      'same botanical family, same number of reference colours, and opposite documentation membership for that '
      'emitted word. For each mode recompute actual prompt token span in each frame, and require same name word count '
      'and native token count for anchor and candidate in both frames. Reject explicit candidate hues in either '
      'name. Intersection across both names also requires the same observed answer in all four anchor conditions. '
      'Compute maximum genus-disjoint bipartite matching using deterministic sorted edges, storing every alternative. '
      'Only an existing measurement can establish same output. No GPU, no assignment of expected model response as '
      'data, no maturity eligibility from the directory listing alone. Material associations of one old and one '
      'unmeasured genus do not enlarge the all-new physical pairs or open their gate.')


def verify(cli):
    src=paired.organ.OUT
    files=[(paired.OUT,paired.RUN,['questions.jsonl','conclusion.json','partner-gaps.json']),
           (src,paired.organ.RUN,['questions.jsonl','protocol.json']),
           (catalogue.OUT,catalogue.RUN,['case_results.jsonl','protocol.json','conclusion.json']),
           (BODY,'fruit-visible-part-source-audit-v1',['case_results.jsonl'])]
    parent={}
    for root,rid,names in files:parent[rid]=catalogue.verify(cli,root,rid,names)
    plan=read(paired.OUT/'protocol.json')
    spec=dict(rule=RULE,parents=parent,directory_method=catalogue.METHOD,selection=file_sha(Path(paired.__file__)))
    plan.update(title='按实测自由回答和双问法的名称长度，从旧目录找待实测果色配对',
                principle='Match archived physical descriptions and exact in-context name token lengths to prespecified deficits.',
                objective=RULE,criteria=RULE,hypothesis='Previously sourced new genera may meet all material-only constraints for some gaps.',
                alternatives='Missing families or aliases, answer instability, listed colour may describe another developmental stage.',
                analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(spec),code_sha256=file_sha(Path(__file__)),
                              required_artifact_roles=['questions','case_results','protocol','results','script','log','reproducibility']))
    if not (OUT/'registration.json').exists():
        live={};terms=[METHOD,catalogue.METHOD,paired.METHOD]
        for term in terms:
            hit=cli.request('/runs?'+urlencode(dict(method=term,limit=100)))
            live[term]=dict(total=hit['total'],ids=[a['id'] for a in hit['items']])
        assert not live[METHOD]['total'] and live[catalogue.METHOD]['total']>=1
        save(OUT/'exact-search.json',live)
        validate_plan(plan);pf=cli.preflight(plan)
        assert any(r['run_id']==paired.RUN and 'same_acquisition_key' in r['reasons'] for r in pf['matches'])
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',pf)
        save(OUT/'registration.json',cli.start(pf,RUN,'analysis_only','只查同答语料缺口能否从旧独立名录补配，不增加测量次数。',paired.RUN))
    frozen=read(OUT/'protocol.json')['analysis']
    if frozen['code_sha256']!=plan['analysis']['code_sha256']:
        assert frozen['code_sha256']==file_sha(OUT/'registered-source.py')
        plan['analysis']['code_sha256']=frozen['code_sha256']
    assert frozen==plan['analysis']


def inspect():
    qs=lines(paired.OUT/'questions.jsonl')
    old={q['genus'] for q in qs}|{q['genus'] for q in lines(paired.organ.OUT/'questions.jsonl')}
    anchors=defaultdict(dict)
    for q in qs:
        if q['cohort']=='held':anchors[q['genus']][q['mode'],q['frame']]=q
    assert len(old)==140 and len(anchors)==48
    dirs=lines(catalogue.OUT/'case_results.jsonl')
    tok=Tokenizer.from_file(str(MDL/'tokenizer.json'))
    assert file_sha(MDL/'tokenizer.json')==read(paired.OUT/'protocol.json')['acquisition']['tokenizer_sha256']
    seeds=next(iter(anchors.values()))
    body_reviews={r['taxon']:r for r in lines(BODY/'case_results.jsonl')}
    valid=[]
    for r in dirs:
        if r['genus'] in old or not r.get('gbif_id'):continue
        if any(w in s.lower() for w in paired.organ.HUES for s in (r['alias'],r['taxon'])):continue
        sizes=[]
        for mi,(mode,display) in enumerate([('common',r['alias']),('latin',r['taxon'])]):
            frame_sizes=[]
            for frame in (0,1):
                seed=seeds[mode,frame]
                text=seed['prompt'].replace('\nPlant: '+seed['display']+'.','\nPlant: '+display+'.')
                body='<|im_start|>user\n'+text+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
                stem=body.index('\nPlant: ')+len('\nPlant: ')
                end=stem+len(display)
                assert body[stem:end]==display
                e=tok.encode(body,add_special_tokens=False)
                frame_sizes.append(sum(lo<end and hi>stem for lo,hi in e.offsets))
            assert frame_sizes==r['lengths'][mi] and len(display.split())==r['words'][mi]
            sizes.append(frame_sizes)
        review=body_reviews.get(r['taxon'])
        if review and review['appendage_conflict']:continue
        valid.append({**r,'prior_body_review':review['review'] if review else None})
    all_matches=[];metrics={}
    for mode in ('common','latin','both'):
        modes=('common','latin') if mode=='both' else (mode,)
        edges=defaultdict(list)
        for genus,cells in sorted(anchors.items()):
            a=[cells[m,f] for m in modes for f in (0,1)]
            if any(not q['valid'] for q in a) or len({tuple(q['generated']) for q in a})!=1 or len({q['answer'] for q in a})!=1:continue
            first=a[0];word=first['word']
            for r in valid:
                if r['family']!=first['family'] or len(r['colors'])!=len(first['refs']) or (word in r['colors'])==first['listed']:continue
                if not all((r['lengths'][int(q['mode']=='latin')][q['frame']],r['words'][int(q['mode']=='latin')])==(q['length'],q['words']) for q in a):continue
                record=dict(view=mode,anchor=genus,anchor_display=[q['display'] for q in a],anchor_cases=[q['case_id'] for q in a],
                            anchor_answer=word,anchor_refs=first['refs'],anchor_source=first['source'],candidate=r,observed_candidate_answer=None,
                            status='directory_match_only; candidate model response and independent ripe-fruit-body evidence unverified')
                edges[genus,r['genus']].append(record)
        selected={p if p in edges else p[::-1] for p in paired.match(edges)}
        choices=[]
        for pair in sorted(edges):
            for i,r in enumerate(sorted(edges[pair],key=lambda x:(x['candidate']['taxon'],x['candidate']['alias']))):
                r['selected']=pair in selected and i==0
                if r['selected']:choices.append([r['anchor'],r['candidate']['taxon'],r['candidate']['alias'],r['anchor_answer']])
                all_matches.append(r)
        metrics[mode]=dict(genus_edges=len(edges),maximum_disjoint=len(selected),selected=choices)
    return qs,all_matches,dict(rows_in_directory=len(dirs),retained_rows=len(valid),retained_genera=len({r['genus'] for r in valid}),
                              audited_exposed_genera=len(old),views=metrics,new_measured_pairs=0,new_confirmed_mature_pairs=0,gpu_seconds=0)


def main():
    checked_dir(OUT,48*2**20,operation='从独立目录补齐同科异属物名候选')
    cli,c=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE);assert_closed(c)
    if (OUT/'server-receipt.json').exists():readback(c,OUT,RUN,read(OUT/'server-receipt.json'));return
    verify(cli)
    qs,rows,summary=inspect()
    write_questions(OUT/'questions.jsonl',[q for q in qs if q['cohort']=='held'])
    write_questions(OUT/'case_results.jsonl',rows);save(OUT/'conclusion.json',summary)
    (OUT/'runtime.log').write_text('Reused catalogue descriptions and explicit genus exposure sets. Verified both name spans and maximum disjoint capacity; no new model answers.\n',encoding='utf8')
    files={'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','protocol.json':'protocol','runtime.log':'log',
           'registration.json':'reproducibility','centre-search.json':'reproducibility','exact-search.json':'reproducibility','preflight.json':'reproducibility'}
    for p in (Path(__file__),Path(paired.__file__)):
        shutil.copyfile(p,OUT/p.name);files[p.name]='script'
    if (OUT/'registered-source.py').is_file():
        files['registered-source.py']='script'
        save(OUT/'implementation-note.json',dict(registered=file_sha(OUT/'registered-source.py'),executed=file_sha(Path(__file__)),
              reason='Two technical attempts stopped before pair scoring, at tokenizer initialization and the first lookup of prior fruit-body reviews. Import the frozen model path and distinguish review dictionary from prompt string. Frozen scoring and material rules are identical.'))
        files['implementation-note.json']='reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in files.items()]))
    r=cli.submit(RUN,OUT/'archive-files.json','completed','按实际问法核验多颜色资料配对，以未测身份保存。')
    readback(c,OUT,RUN,r);print('Verified',len(r['artifacts']),flush=True)


if __name__=='__main__':main()
