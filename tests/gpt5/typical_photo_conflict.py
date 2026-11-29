"""Pre-register an answer-blind comparison of typical colour and observed instance colour."""
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode
from normed_object_names import BASE, ROOT, Client, checked_dir, digest, file_sha, lines, read, save, validate_plan, write_lines
from within_class_colour import SOURCE, WN_SHA

OUT=BASE/'typical_photo_conflict_v1'
TITLE='人类典型色与跨图稳定色相反时，旧无提示原答的鉴别能力'
METHOD='unaided-human-modal-versus-stable-photo-modal.v1'
WHY='先在完整开放物名母表上冻结人类调查与异图实拍主色的分歧，再检验旧完整原答能否区分两种参照。'
RULE=dict(human='Retain original terms and scope. CoDa >=.70 and lead >=.20 on published eleven-colour weighted shares. Memory Colors documented 8/11, Tanaka/Nagai direct typical-colour agreement >=70%, no uncertain table readings. Memory descriptors a/an/the/empty generic, other body/part restrictions kept apart. Kim sighted naming original modal response >=.75 and at least 12 naming respondents; instance-consistency ratings are separate. Human source conflicts fail consensus; separately report >=2 corroborating sources. CoDa and reratings of same respondents count once. Other measures without reported hue excluded.',
    photo='Canonical English word normalized by lowercase WordNet-style spacing. Include original exact surface in each labelled VG object with exactly one resolved WordNet 3.0 offset, including equivalent sense synonyms; require known noun lemma in that sense for strict status. Split distinct image IDs with previously adopted image hash, remove ALL images from VAW validation and test first. One object one fractional vote over recorded colours, then equal weight per image. On BOTH frozen splits independently require >=8 photos, modal share >=.65 and lead >=.20, same unique mode. Record missing, multicolour, weak, disagreeing splits and exact role. Sources whose underlying photo identities cannot be compared must not be called independent collections.',
    identity='Seal external-only material before reading any model responses in this round. Count even ambiguous word meanings, state, body/peel/fruit, packaging, material and direct colour cues in a generous conflict upper bound first. For strict admission require exact WordNet sense, matching surface, unique ordinary direct hypernym and specific, same whole physical referent/part/state in both sources. Manually adjudicate every strong disagreement before case scoring using only external source definitions. A broad synonym sensitivity may pool dictionary-compatible surfaces of a mono-sense-labelled item; keep separate from exact-word primary and never rescue a failed gate. Report unmet requirements and sensitivity to source selection.',
    behavior='Before opening models require >=24 independent parent families with compatible strong opposing references. Select at most one name per parent by number of agreeing human surveys then frozen hash. Only count whole, natural-ended, unique unaided English prompts on unchanged snapshot; both archived name-only wording frames with preexisting semantic scoring. Record EOS, unrecognized, mixed, both and neither, score signed +1 human / -1 photo / 0 other including censored, weighted equally by family in each frame. A directional claim requires both frames same direction, magnitude >=.15 and 99% paired parent bootstrap CI excluding zero. Also list strict lexical results. Archive all missing and caps. Independent 24 disjoint object pairs and the original behavior/prediction tests still required for model intervention. No new Qwen inference, no tuning from exposed data.',
    secondary='NEI published object-label metadata only: measure upper bound on compatible, distinct labelled photos that could supply a held reference for named human objects, without opening original photos or interpreting mask colours. Image labels are strings and can describe multiple objects. No typical-colour labels supplied by this metadata. No photo-to-neuron or cross-data independence claim.')

SOURCES={'human':(BASE/'human_feature_colour_material_v1',['questions.jsonl','sources.json']),
    'kim':(BASE/'unaided_consistency_norms_v1',['human-aggregate.json','author-source.json']),
    'photo':(SOURCE,['photo-instances.tsv.gz','external-inventory.json']),
    'latest':(BASE/'named_photo_colour_v1',['conclusion.json','protocol.json']),
    'vaw':(BASE/'vaw_colour_polarity_v1',['source.json']),
    'native':(BASE/'unaided_name_colour_memory_v1',['questions.jsonl','case_results.jsonl','protocol.json']),
    'replay':(BASE/'colour_identity_request_join_v1',['物品原值-3D.html','view-check.json','case_results.jsonl'])}

def history(token):
    checked_dir(OUT,400*2**20,operation='人类典型色与稳定实拍色的来源查重')
    c=Client(token_file=token);hits=[]
    for k,s in [('method',METHOD),*(('q',v) for v in ('典型色','跨图稳定','实拍','调查与照片','正负标注','人类典型色与模型','照片颜色预测','MSRA','NEI','前景遮罩','同类与近类'))]:
        j=c.request('/runs?'+urlencode({k:s,'limit':80}));hits.append(dict(query=s,total=j['total'],runs=[(x['id'],x['plan']['title']) for x in j['items']]))
    assert hits[0]['total']==0
    parents={}
    for tag,(folder,files) in SOURCES.items():
        original=read(folder/'server-receipt.json');rid=original['run_id'];ack=c.request('/runs/'+rid+'/receipt?verify=true')
        assert ack['readback_verified'] and original['receipt_sha256']==ack['receipt_sha256'] and not ack['missing_core_roles']
        hashes={a['name']:a['sha256'] for a in ack['artifacts']}
        assert all(file_sha(folder/n)==hashes[n] for n in files)
        parents[tag]=dict(run=rid,receipt=ack['receipt_sha256'],files={n:hashes[n] for n in files},review=ack['evidence_status'])
    save(OUT/'history.json',dict(queries=hits,parents=parents,increment=WHY,scope='Run metadata plus seven available parent receipts; all analytic outcome files checked by byte hash without reading responses. Private search in prior lineage was budget-limited. No unopened experimental outcomes used.'))
    print('Seven receipts verified',flush=True)

def freeze(token):
    from typical_photo_references import collect_human
    h=read(OUT/'history.json')
    refs=collect_human();q=[dict(case_id=n,name=n,sources=sorted({v['source'] for v in vs})) for n,vs in sorted(refs.items())]
    write_lines(OUT/'questions.jsonl',q);sha=file_sha(OUT/'questions.jsonl');entry=file_sha(Path(__file__))
    from real_object_color_material import OUT as CODA
    coda=file_sha(CODA/'model-objects.jsonl');assert coda==read(SOURCE/'external-inventory.json')['files']['model-objects.jsonl']
    vaw=read(SOURCES['vaw'][0]/'source.json')
    assert all(file_sha(SOURCES['vaw'][0]/(s+'.json'))==vaw['data/'+s+'.json']['sha256'] for s in ('test','val'))
    assert file_sha(BASE/'within_class_color_v1/wordnet.zip')==WN_SHA
    deps={n:file_sha(Path(__file__).with_name(n)) for n in ('typical_photo_references.py','named_photo_score.py','typical_photo_decision.py','unaided_colour_answer_parser.py')}
    sel=dict(rules=RULE,parents=h['parents'],coda=coda,vaw=vaw,wn=WN_SHA,dependencies=deps,nei=read(OUT/'nei-source.json'))
    old=read(SOURCES['latest'][0]/'protocol.json')
    p=old|dict(title=TITLE,objective=WHY,principle=RULE['photo'],hypothesis='在人类典型色及实拍色各自稳定但指向不同答案时，无提示选词更贴近人类给出的典型色。',alternatives=RULE['identity'],criteria=RULE['behavior'],entrypoint_sha256=entry,execution_args=['material','decision'],dataset=old['dataset']|dict(id=METHOD,revision=sha,case_count=len(q),content_sha256=sha,questions_file_sha256=sha,split_manifest_sha256=digest(RULE),exposure='Published human reports, photography and previously archived open prompts only. Open materials do not constitute new holdout model families.'),
        analysis=dict(method_version=METHOD,code_sha256=digest([entry,deps]),selection=sel,scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(p);save(OUT/'protocol.json',p);c=Client(token_file=token);pf=c.preflight(p);save(OUT/'preflight.json',pf)
    assert all('same_analysis_key' not in m['reasons'] for m in pf['matches'])
    save(OUT/'registration.json',c.start(pf,'typical-photo-conflict-'+digest(p)[:18],'analysis_only',WHY,h['parents']['latest']['run']))
    shutil.copyfile(__file__,OUT/'test.py');print(read(OUT/'registration.json')['id'],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='material':
        from typical_photo_references import seal
        seal()
    elif sys.argv[1]=='decision':
        from typical_photo_decision import decide
        decide()
