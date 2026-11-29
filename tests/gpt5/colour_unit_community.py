"""Registered reuse of native last-block fields to study colour-word co-attribution."""
import json
import shutil
import sys
from pathlib import Path
from urllib.parse import urlencode
from colour_request_join import BASE, ROOT, Client, checked_dir, digest, file_sha, read, save, validate_plan, write_lines

OUT = BASE/'colour_word_communities_v1'
METHOD = 'qwen14b-open-noun-nextword-coattribution.v1'
TITLE = '无档案物名回答的 B39 单元是否在扣除入选频率后共同推动色词'
WHY = '按实际首个生成词的对数概率复算全宽逐题带符号归因，冻结社区后与保边际置换、同词频和非颜色输出对照；查清已有原场能支持哪一层结论。'


def history(token):
    checked_dir(OUT, 512*2**20, operation='无提示物名逐词共归因查重')
    client = Client(token_file=token)
    queries = []
    for field,term in [('method',METHOD), *(('q',s) for s in ['神经元社区','共同归因','共归因','community','自然语料','next-token','绿灰','随机单元','无档案物名','原生选词','全部单元写入','全词表'])]:
        result = client.request('/runs?'+urlencode({field:term,'limit':100}))
        queries.append(dict(field=field,query=term,total=result['total'],items=[(r['id'],r['plan']['title']) for r in result['items']]))
    parents={}
    for key in ['photo_colour_random_readout_v1','photo_colour_native_coverage_v1','colour_identity_request_join_v1','egg_clutch_identity_v1']:
        close=read(BASE/key/'closeout.json')
        receipt=client.request('/runs/'+close['run']+'/receipt?verify=true')
        assert receipt['readback_verified'] and not receipt['missing_core_roles'] and receipt['receipt_sha256']==close['receipt']
        parents[key]=dict(run=close['run'],receipt=close['receipt'],evidence=receipt['evidence_status'],
                          files={a['name']:a['sha256'] for a in receipt['artifacts']},folder=close.get('work',str((BASE/key).relative_to(ROOT))))
    save(OUT/'history.json',dict(queries=queries,parents=parents,increment=WHY))
    for q in queries:
        print(q['query'],q['total'],q['items'][:8])


if __name__ == '__main__' and sys.argv[1]=='history':
    history(sys.argv[2])


def sources(token):
    from name_choice_crossfit import WORK
    client=Client(token_file=token)
    h=read(OUT/'history.json')
    assert h['queries'][0]['total']==0
    manifests={}
    configs={
        'flowers': (BASE/'flower_native_endpoint_v1',None),
        'flower_fields': (WORK,None),
        'objects': (BASE/'routine-work/run-atdtix1h',None),
        'minerals': (BASE/'routine-work/run-oncw5p51',None),
    }
    for tag, (w, _) in configs.items():
        local=read(w/'server-receipt.json')
        ack=client.request('/runs/'+local['run_id']+'/receipt?verify=true')
        assert ack['readback_verified'] and ack['receipt_sha256']==local['receipt_sha256']
        fs={a['name']:a['sha256'] for a in ack['artifacts']}
        names={'flowers':['questions.jsonl','case_results.jsonl','protocol.json',*[n for n in fs if n.startswith('full-vocabulary-')]],
               'flower_fields':[f'discovery-{i}-B39.npz' for i in (0,96,192)],
               'objects':['questions.jsonl','case_results.jsonl','protocol.json','all-final-B39.npz'],
               'minerals':['questions.jsonl','case_results.jsonl','protocol.json','mineral-native.npz']}[tag]
        assert all(file_sha(w/n)==fs[n] for n in names)
        manifests[tag]=dict(work=str(w.relative_to(ROOT)),run=ack['run_id'],receipt=ack['receipt_sha256'],
                            review=ack['evidence_status'],files={n:fs[n] for n in names})
    census=[]
    for run,title in next(q['items'] for q in h['queries'] if q['query']=='自然语料'):
        r=client.request('/runs/'+run)
        ack=r.get('receipt') or {}
        census.append(dict(run=run,title=title,state=r['state'],capture=r['plan']['acquisition']['capture'],
                           snapshot=r['plan']['acquisition']['model_snapshot'],method=r['plan']['analysis']['method_version'],
                           names=[a['name'] for a in ack.get('artifacts',[])],review=ack.get('evidence_status')))
    save(OUT/'sources.json',dict(parents=manifests,census=census))
    print('Verified restricted source manifests and open discovery shards.',flush=True)


if __name__=='__main__' and sys.argv[1]=='sources':
    sources(sys.argv[2])

RULE = dict(
    unit='One last-prompt-position event per original input. Open discovery flower inputs only; no sealed items. Independent grouping unit: photo noun sense, flower genus pair, mineral structural family (unknowns one group). Code-key prompts are matched derivative controls kept out of discovery. Retrospective, original answers exposed; no new independently blinded identities.',
    score='Signed A_i times gradient of log probability of the ACTUAL native first token through Wdown, final RMSNorm and lm_head. Use archived BF16 post-B39 y, A, same weights. Smooth local derivative at the native state treating casts as identity. BF16 output distribution from archived complete flower logits; for other domains CPU BF16 native readout. Require native winning ID exact, archived pooled spelling scores within .0001 on nonflower, archived whole vocabulary top on flower. Independently test the smooth derivative; report failures including ties. Save all 17408 signed scores and A, first token and span. No claim of causal contribution. Mark availability of complete original answer.',
    partition='Salt colour-communities-3230 followed by domain and family, SHA256 first byte <128 discovery, remainder evaluation. Keep entire families together even across letter task. Discover on frame 0, confirm in frame 1 on other families. Select one name per family by minimum hash of family and name, same choice across frames, determined before outcomes. All other rows retained as diagnostic. Within (domain, actual first token ID) strata, retain only positive attribution top eight with exactly eight positives and native gate passed. Include only actual basic-colour first words in primary. Strata need 4 independent discovery and 4 evaluation families to count in validation. Noncolour exceptions in direct questions retained.',
    network='Within each discovery stratum of >=4, count repeated unordered pairs. Independence expectation per stratum n_i*n_j/n. Candidate edges need >=4 joint hits and joint hits in >=2 eligible strata. Rank by aggregate positive excess over conditional independence, then joint count and ascending IDs. Retain up to eight positive-excess edges. Freeze IDs before any held attribution scoring. Components of this small candidate edge graph are descriptive, not a whole-network partition or Leiden replication.',
    test='Report each frozen edge in held-out eligible strata. Conditional null uses uniform random two-row Curveball redistributions preserving all column counts and the eight-row budget in each stratum, 999 seeded Monte Carlo draws after burn-in (20*n trades), thin 5*n trades. Per-edge one-sided empirical p, Bonferroni over all frozen edges. Predict co-selection given known actual token/domain using discovery joint probability with Jeffreys smoothing; baseline product of independently smoothed marginals from same stratum. Score Brier on held rows, mean improvement equally over families. Claim conditional recurrence only with >=20 independent held families, >=2 domains with >=8 families each, >=2 decoded colours, excess >0, adjusted p<.05 and Brier improvement >0 for edge. Treat forecasts as retrospective and conditional on observed first token, not future word predictions.',
    control='For held photo-name / code-report controls use the SAME sense and frame with both code assignments. Analyze pairs only where direct output is a colour and both code outputs noncolours; report exact token distribution, code format and guess correctness. Require >=12 held noun pairs and a positive 95% paired noun bootstrap lower bound for common occurrence direct minus mean codes to suggest report selectivity. Codes provide answers in the question and cannot establish general noncolour-task specificity. Seek cue-free different-attribute negative with full A/Y and a matched future preregistered holdout before causal interpretation. If missing, record why; no activation interventions or reopening identity gate of 24.')


def lines(path):
    return [json.loads(s) for s in path.read_text('utf8').splitlines()]


def rankkey(s):
    import hashlib
    return hashlib.sha256(('colour-communities-3230|'+s).encode()).hexdigest()


def freeze(token):
    from collections import defaultdict
    sources=read(OUT/'sources.json')['parents']
    qrows=[]
    for tag in ['flowers','objects','minerals']:
        src=sources[tag]; w=ROOT/src['work']
        for q in lines(w/'questions.jsonl'):
            if tag=='minerals' and q['stage']!='mineral':
                continue
            domain={'flowers':'flower','objects':'object','minerals':'mineral'}[tag]
            family=str(q['family'] if tag=='minerals' else q['family_id'])
            case=domain+'/'+q['case_id']
            span=q['regions'][0]+q['regions'][1] if tag=='flowers' else q['span']
            qrows.append(dict(case_id=case,source_case=q['case_id'],source=tag,family=family,domain=domain,
                frame=int(q['frame']),assignment=q.get('assignment','name'),name=q['noun'],expected=q['expected'],
                prompt=q['prompt'],input_ids=q['input_ids'],span=span,source_run=src['run'],
                split='discovery' if int(rankkey(domain+'|'+family)[:2],16)<128 else 'holdout'))
    groups=defaultdict(set)
    for q in qrows:
        groups[q['domain'],q['family']].add(q['name'])
    for q in qrows:
        fam=q['family'];q['representative']=q['name']==min(groups[q['domain'],fam],key=lambda n:rankkey(fam+'|'+n))
    assert len(qrows)==len({q['case_id'] for q in qrows})==698
    write_lines(OUT/'questions.jsonl',qrows)
    prior=read(ROOT/sources['objects']['work']/'protocol.json')
    assert all(read(ROOT/sources[tag]['work']/'protocol.json')['acquisition']['model_snapshot']==prior['acquisition']['model_snapshot'] for tag in ['flowers','minerals'])
    code=file_sha(Path(__file__))
    deps={n:file_sha(Path(__file__).with_name(n)) for n in ('colour_community_fields.py','colour_community_graph.py')}
    sha=file_sha(OUT/'questions.jsonl'); sel=dict(rules=RULE,deps=deps,history=file_sha(OUT/'history.json'),sources=file_sha(OUT/'sources.json'))
    plan=prior|dict(title=TITLE,objective=WHY,principle=RULE['score'],criteria=RULE['test'],hypothesis='控制物名家族、问法和实际生成词后，部分末层单元仍重复共同支持同一预测。',alternatives='高频单元、输出词身份、问法和色词通用写入均可单独造成表观共现。',
        entrypoint_sha256=code,execution_args=['analyse'],
        dataset=prior['dataset']|dict(id=METHOD,revision=sha,content_sha256=sha,case_count=len(qrows),questions_file_sha256=sha,split_manifest_sha256=digest([(q['case_id'],q['split'],q['representative']) for q in qrows]),exposure=RULE['unit']),
        acquisition=prior['acquisition'],
        analysis=dict(method_version=METHOD,selection=sel,code_sha256=digest([code,deps]),scoring_sha256=digest(RULE),required_artifact_roles=['questions','native_field','case_results','results']))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    c=Client(token_file=token); pf=c.preflight(plan);save(OUT/'preflight.json',pf)
    assert not any('same_analysis_key' in m['reasons'] for m in pf['matches'])
    reg=c.start(pf,'colour-communities-'+digest(plan)[:18],'analysis_only',WHY,sources['objects']['run'])
    save(OUT/'registration.json',reg);shutil.copyfile(__file__,OUT/'test.py')
    print(reg['id'],len(qrows),flush=True)


if __name__=='__main__' and sys.argv[1]=='freeze':
    freeze(sys.argv[2])
if __name__=='__main__' and sys.argv[1]=='analyse':
    from colour_community_fields import prepare, compute
    from colour_community_graph import discover, evaluate
    p=read(OUT/'protocol.json')
    assert file_sha(Path(__file__))==p['entrypoint_sha256'] and (OUT/'registration.json').is_file()
    assert all(file_sha(Path(__file__).with_name(n))==v for n,v in p['analysis']['selection']['deps'].items())
    inputs=prepare(p)
    compute(inputs,'discovery')
    discover()
    compute(inputs,'holdout')
    evaluate()
