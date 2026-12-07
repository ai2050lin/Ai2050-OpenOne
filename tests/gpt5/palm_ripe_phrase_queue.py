"""Audit the free-text descriptors behind PalmTraits primary colours before prioritising source work."""
from itertools import combinations
from pathlib import Path
import re
import shutil
from urllib.parse import urlencode
import networkx as nx

import palm_howea_thrinax_evidence as previous
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,
                                         digest,file_sha,read,readback,save,validate_plan,write_questions)

OUT=previous.OUT.parent/'palm_ripe_phrase_queue_v1'
RUN='palm-ripe-phrase-queue-v1'
METHOD='palm-ripe-phrase-queue.v1'
RULE=('Inspect every taxon in the previous 40-name pending PalmTraits/IDtools overlap, including the '
      'two just reviewed. Preserve primary colour AND full organ description. Count different explicit basic '
      'colour words after normalizing grey/gray. Conservatively defer a multi-basic-hue phrase even if stages '
      'may explain it, plus any compound shade markers such as maroon or crimson, or unrecognized hue. '
      'Never call a singleton-text record a verified ripe colour. For each other record, keep original '
      'cue-free unambiguous English IDtools aliases and native word/token counts in both frames. Enumerate '
      'all unordered same-family, different unused genera with opposite red membership and equal lengths. '
      'Report maximum genus-disjoint matching (capacity only), remaining primary pages and aliases to seek. '
      'Reconcile Howea with the actual orange-to-red-at-maturity source text and retain it only as a '
      'variable-colour contrast with white. Zero new inference or change to verified strict material count.')


def main():
    checked_dir(OUT,24*2**20,operation='逐条核对成熟果实色名与来源候选缺口')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    study=previous.predecessor
    palms=previous.PALMS
    verify=palms.parent.prev.verify
    origins=[verify(cli,previous.OUT,previous.RUN,['conclusion.json','case_results.jsonl','protocol.json','questions.jsonl']),
             verify(cli,study.OUT,study.RUN,['conclusion.json']),
             verify(cli,study.prior.study.OUT,study.prior.study.RUN,['sheets.json']),
             verify(cli,palms.OUT,palms.RUN,['index.json','case_results.jsonl']),
             verify(cli,palms.parent.prev.OUT,palms.parent.prev.RUN,['directory.json']),
             verify(cli,palms.parent.OUT,palms.parent.RUN,['case_results.jsonl','source-identity.json'])]
    spec=dict(rule=RULE,sources=origins)
    if not (OUT/'registration.json').exists():
        hist={}
        for key,term in [('method',METHOD),('method',previous.METHOD),('q','PalmTraits')]:
            r=cli.request('/runs?'+urlencode({key:term,'limit':100}))
            hist[term]=dict(total=r['total'],runs=[n['id'] for n in r['items']])
        assert hist[METHOD]['total']==0
        save(OUT/'centre-search.json',hist)
        plan=read(previous.OUT/'protocol.json')
        plan.update(title='40 个待查棕榈的真实色彩描述与原问法等长候选上限',objective=RULE,criteria=RULE,
            principle='Separate the primary-colour field from the verbatim fruit-colour description before looking up external confirmation.',
            alternatives='Maturity may explain some deferred colour ranges. The available dictionary can miss unrecognized hues.',
            hypothesis='A trait-level primary colour can conceal multiple mature fruit hues; qualifying aliases may constrain candidate supply.',
            analysis=dict(method_version=METHOD,selection=spec,code_sha256=file_sha(Path(__file__)),scoring_sha256=digest(spec),
                          required_artifact_roles=['questions','case_results','results','protocol','script','log','reproducibility']))
        validate_plan(plan)
        check=cli.preflight(plan)
        assert any(x['run_id']==previous.RUN and 'same_acquisition_key' in x['reasons'] for x in check['matches'])
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',check)
        save(OUT/'registration.json',cli.start(check,RUN,'analysis_only','逐属核对主色与果体原文的冲突并明确可补证的等长候选。',previous.RUN))
    assert read(OUT/'protocol.json')['analysis']['code_sha256']==file_sha(Path(__file__))
    candidates=read(study.OUT/'conclusion.json')['unreviewed']
    records={r['taxon']:r for r in palms.parent.lines(palms.parent.OUT/'case_results.jsonl')}
    sheets=read(study.prior.study.OUT/'sheets.json')
    old=palms.parent.old
    names={}
    def add(n,aliases):
        for a in aliases:names.setdefault(old.bot.norm(a),set()).add(n)
    for n,c in sheets.items():add(n,c['aliases'])
    for c in read(palms.OUT/'index.json')['cards'].values():add(c['taxon'] or c['display'],c['aliases'])
    for c in palms.parent.lines(palms.OUT/'case_results.jsonl'):add(c['title'] or c['taxon'],c['aliases'])
    for n,c in read(palms.parent.prev.OUT/'directory.json')['cards'].items():add(n,c['aliases'])
    lengths=old.native_lengths()
    used={'Crataegus','Pseudocydonia','Adonidia','Cyrtostachys','Ptychosperma','Chamaedorea'}
    colors=sorted(palms.parent.COLORS)
    terms=re.compile(r'\b('+'|'.join(colors)+r')\b',re.I)
    rows=[];forms=[]
    for n in candidates:
        data=records[n]
        desc=data['description'].lower().replace('grey','gray')
        found=sorted(set(terms.findall(desc)))
        # Unknown words remain visible in the full text; only previously specified shade terms receive automatic flags.
        shades=re.findall(r'\b(?:maroon|crimson|scarlet|burgundy|violet|indigo|amber|bluish|brownish|reddish|yellowish|purplish|blackish|greenish)\b',desc)
        simple=found==[data['colour']] and not shades
        nameforms=[]
        for a in sheets[n]['aliases']:
            if sheets[n]['verified'] and old.identity_ok(a,n) and names[old.bot.norm(a)]=={n}:
                form=dict(taxon=n,genus=n.split()[0],colour=data['colour'],alias=a,latin=list(lengths(n,'latin')),
                          common=list(lengths(a,'common')),words=len(a.split()),idtools=sheets[n]['url'])
                nameforms.append(form)
                if simple and form['genus'] not in used:forms.append(form)
        rows.append(dict(taxon=n,primary=data['colour'],verbatim=data['description'],basic_words=found,shade_flags=shades,
                         text_single_basic=simple,already_used=n.split()[0] in used,options=nameforms))
    edges=[];graph=nx.Graph()
    for a,b in combinations(forms,2):
        if a['genus']==b['genus'] or (a['colour']=='red')==(b['colour']=='red'):continue
        if any(a[k]!=b[k] for k in ('common','latin','words')):continue
        edges.append([a,b]);graph.add_edge(a['genus'],b['genus'])
    match=sorted(sorted(edge) for edge in nx.max_weight_matching(graph,maxcardinality=True))
    howea=next(r for r in rows if r['taxon']=='Howea forsteriana')
    assert howea['basic_words']==['orange','red'] and 'at maturity' in howea['verbatim'] and not howea['text_single_basic']
    save(OUT/'conclusion.json',dict(candidate_species=len(rows),text_single_basic=sum(r['text_single_basic'] for r in rows),
        multiple_basic=sum(len(r['basic_words'])>1 for r in rows),same_length_species_pairs=len({tuple(sorted([a['taxon'],b['taxon']])) for a,b in edges}),
        name_pairs=len(edges),genus_edges=len(graph.edges),maximum_disjoint_upper_bound=len(match),example_genus_matching=match,
        strict_verified=read(previous.OUT/'conclusion.json')['strict_count'],target=12,howea_reason=howea['verbatim'],
        not_checked='New organ/stage documentation, independent alias source, GBIF and conflict checks for the remaining prospective species.',
        gpu_seconds=0))
    write_questions(OUT/'case_results.jsonl',rows);save(OUT/'candidate-pairs.json',dict(pairs=edges))
    shutil.copyfile(previous.OUT/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(__file__,OUT/Path(__file__).name)
    (OUT/'runtime.log').write_text('Reviewed the original free text and exact name lengths. No new forward pass.\n',encoding='utf8')
    files={'questions.jsonl':'questions','protocol.json':'protocol','case_results.jsonl':'case_results','candidate-pairs.json':'reproducibility',
           'conclusion.json':'results','runtime.log':'log','centre-search.json':'reproducibility','preflight.json':'reproducibility',
           'registration.json':'reproducibility',Path(__file__).name:'script'}
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items()]))
    rec=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json','completed','所有旧描述逐物保留，分开配对容量和已核实材料。')
    readback(center,OUT,RUN,rec)
    print(rec['receipt_sha256'],read(OUT/'conclusion.json'),flush=True)


if __name__=='__main__':main()
