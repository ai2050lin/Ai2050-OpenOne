"""Resolve actual first-token switches against full native logit gaps on the fallible-report recordings."""
import json
from collections import Counter
from pathlib import Path
import shutil
from urllib.parse import urlencode

import numpy as np
from tokenizers import Tokenizer

import colour_source_fallible_card as original
import white_source_protocol_transfer as transfer
from green_source_shape_technical import (
    CENTER, MDL, TOKEN_FILE, Center, Client, assert_closed, checked_dir, digest, file_sha,
    read, readback, save, validate_plan, write_questions,
)
from white_source_shape_field_preflight import lines


HERE = Path(__file__).resolve().parent
OUT = HERE / 'result/fallible_native_flip_audit_v1'
RUN = 'fallible-native-flip-audit-v1'
METHOD = 'fallible-native-flip-audit.v1'
COMPARISONS = [('recall', 'agree'), ('recall', 'conflict'), ('agree', 'conflict')]
RULE = (
    'Open, previously observed 48 white-object families in two frames; use the previous 16/32 grouping. '
    'Main descriptive denominator is the 32 previously examined evaluation families in each frame with no exclusions. '
    'Recover unrestricted top two from the complete saved BF16 next-token scores using lowest token ID for ties. '
    'Compare no report to white, no report to gray, and white to gray. Distinguish token aliases, actual white/gray '
    'changes, outside-palette changes, and exact ties on either end. A robust crossing requires a switch of canonical '
    'colour, both native top-to-runner gaps >=0.5 and both white/gray joint masses >=0.8; also report gap >=2. '
    'Stratify by frame and actual option order; retain both directions, all unchanged pairs and known shape controls. '
    'For each contrast and direction separately require >=12 evaluation families with the same robust crossing in both '
    'frames and both written-shape answers correct to nominate a repeated crossing. Preserve the original conflict-near '
    'gate separately. These are descriptive reuse and screening, not held-out confirmation or neural intervention. '
    'Prepare the missing opposite order for every colour question, verify native token swaps and deduplicate within the '
    'observed panel. Do not run these proposed inputs. Zero GPU minutes.'
)


def sources(client):
    loc = read(original.OUT / 'run-location.json')
    work = Path(read(Path(loc['record']) / 'review.json')['scratch'])
    parents = {}
    for run, root, names in [
        (loc['run_id'], work, ['questions.jsonl', 'case_results.jsonl', 'protocol.json', 'screen.json',
                               *[f'clean-{i:03}.npz' for i in range(0,384,48)]]),
        (transfer.RUN, transfer.OUT, ['protocol.json','case_results.jsonl','conclusion.json']),
    ]:
        rec = client.request('/runs/' + run + '/receipt?verify=true')
        assert rec['readback_verified'] and rec['receipt_sha256'] == read(root/'server-receipt.json')['receipt_sha256']
        hashes = {a['name']:a['sha256'] for a in rec['artifacts']}
        for name in names:
            assert file_sha(root/name) == hashes[name], name
        parents[run] = dict(receipt=rec['receipt_sha256'], files={n:hashes[n] for n in names})
    return loc['run_id'], work, parents


def register(cli, parent, work, parents):
    plan = read(work/'protocol.json')
    parts = read(transfer.OUT/'protocol.json')['analysis']['selection']['split']
    spec = dict(rule=RULE, split=parts, parents=parents, arms=COMPARISONS,
                palette=plan['analysis']['selection']['palette'],
                helper_sha={p.name:file_sha(p) for p in [Path(original.__file__), HERE/'fallible_native_flip.html']})
    plan.update(title='可错报告改变首词时，全词表领先多少，同物能否跨问法复现', objective=RULE, criteria=RULE,
                principle='Reconstruct native unrestricted first decisions and their nearest competitors for each fixed question.',
                hypothesis='Some report-driven changes could reflect stable same-object reversals after ties are excluded.',
                alternatives='Option order, report phrasing, token aliases, or low confidence.',
                analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(spec),
                              code_sha256=file_sha(Path(__file__)),required_artifact_roles=[
                                  'questions','case_results','protocol','log','results','script','reproducibility']))
    validate_plan(plan)
    if not (OUT/'registration.json').exists():
        search = {}
        for key,val in [('method',METHOD),('method',transfer.METHOD),('method',original.METHOD),('q','可错'),('q','选项顺序')]:
            result = cli.request('/runs?' + urlencode({key:val,'limit':100}))
            search[val] = dict(total=result['total'],ids=[r['id'] for r in result['items']])
        assert search[METHOD]['total'] == 0
        save(OUT/'centre-search.json',search)
        pf = cli.preflight(plan)
        assert any(r['run_id']==parent and 'same_acquisition_key' in r['reasons'] for r in pf['matches'])
        save(OUT/'preflight.json',pf)
        save(OUT/'protocol.json',plan)
        save(OUT/'registration.json',cli.start(pf,RUN,'analysis_only','逐题重算全词表领先距离、真反转与缺失顺序。',parent))
    frozen=read(OUT/'protocol.json')['analysis']
    active=json.loads(json.dumps(plan['analysis']))
    if active['code_sha256']!=frozen['code_sha256']:
        assert file_sha(OUT/'registered-source.py')==frozen['code_sha256']
        active['code_sha256']=frozen['code_sha256']
    assert active==frozen
    return spec,plan['acquisition']['tokenizer_sha256']


def decode_full(work, questions, recorded, palette, tokenizer):
    values = {}
    for path in sorted(work.glob('clean-*.npz')):
        with np.load(path, allow_pickle=False) as data:
            assert set(data.files)=={'clean','case_ids'}
            bits = data['clean']
            assert bits.dtype == np.uint16 and bits.shape[0] == 48
            for case_id, row in zip(data['case_ids'].tolist(),bits,strict=True):
                q = questions[case_id]
                assert case_id not in values
                score = original.score(row,palette,q['shape'])
                assert score==recorded[case_id],case_id
                logits = (row.astype(np.uint32)<<16).view(np.float32)
                assert np.isfinite(logits).all()
                first = score['top']
                v1 = float(logits[first])
                ties = int(np.count_nonzero(logits==v1))
                logits[first] = -np.inf
                second = int(np.argmax(logits))
                v2 = float(logits[second])
                values[case_id] = dict(**score,runner=second,top_text=tokenizer.decode([first]),
                                       runner_text=tokenizer.decode([second]),top_logit=v1,runner_logit=v2,
                                       gap=v1-v2,top_ties=ties)
        print('verified native logits',len(values),'/',len(questions),flush=True)
    assert set(values)==set(questions)
    return values


def compare(a,b):
    labels = (a['label'],b['label'])
    between = set(labels)=={'white','gray'}
    token_change = a['top']!=b['top']
    gap = min(a['gap'],b['gap'])
    mass = min(a['p_two'],b['p_two'])
    return dict(direction='→'.join(labels),between=between,token_change=token_change,
                alias=token_change and labels[0]==labels[1] and labels[0] in ('white','gray'),
                outside=token_change and not set(labels)<={'white','gray'},
                tie=gap==0,robust=between and gap>=.5 and mass>=.8,
                wide=between and gap>=2 and mass>=.8,min_gap=gap,min_mass=mass,
                margin_change=b['white_minus_gray']-a['white_minus_gray'])


def counts(items):
    return dict(n=len(items),**{k:sum(x[k] for x in items) for k in ('token_change','between','alias','outside','tie','robust','wide')},
                tied_changes=sum(x['token_change'] and x['tie'] for x in items),
                crossing_direction=dict(Counter(x['direction'] for x in items if x['between'])),
                robust_direction=dict(Counter(x['direction'] for x in items if x['robust'])))


def prepare_opposite(questions, tokenizer):
    known={tuple(q['input_ids']) for q in questions.values()}
    generated=set()
    for q in questions.values():
        if q['arm']=='shape':
            continue
        old=q['choices']
        new=' or '.join(reversed(old.split(' or ')))
        assert q['prompt'].count(old)==1
        prompt=q['prompt'].replace(old,new)
        def chat_ids(body):
            wrapped='<|im_start|>user\n'+body+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
            return tokenizer.encode(wrapped,add_special_tokens=False).ids
        assert chat_ids(q['prompt'])==q['input_ids']
        ids=chat_ids(prompt)
        diff=[j for j,(a,b) in enumerate(zip(ids,q['input_ids'],strict=True)) if a!=b]
        assert len(diff)==2 and [ids[i] for i in diff]==[q['input_ids'][i] for i in reversed(diff)]
        key=tuple(ids)
        assert key not in known and key not in generated
        generated.add(key)
        yield dict(case_id=q['case_id']+'-swapped',base=q['case_id'],family=q['family'],frame=q['frame'],arm=q['arm'],
                   choices=new,prompt=prompt,input_ids=ids,changed_positions=diff,measured=False)


def panels(questions, values, spec):
    idx={(q['family'],q['frame'],q['arm']):q for q in questions.values()}
    families=sorted(spec['split']['fit']+spec['split']['test'])
    rows=[]
    for family in families:
        for frame in (0,1):
            items={k:idx[family,frame,k] for k in original.ARMS}
            a,b=[items[k]['input_ids'] for k in ('agree','conflict')]
            assert sum(i!=j for i,j in zip(a,b,strict=True))==1
            suffix='Considering the object' if frame==0 else 'Weigh the object'
            assert len({items[k]['prompt'].split(suffix)[1] for k in ('recall','agree','conflict')})==1
            q=items['recall']
            scores={k:values[v['case_id']] for k,v in items.items()}
            rows.append(dict(family=family,noun=q['noun'],frame=frame,order=q['choices'],shape=q['shape'],
                             cohort='test' if family in spec['split']['test'] else 'fit',scores=scores,
                             ids={k:v['case_id'] for k,v in items.items()},prompts={k:v['prompt'] for k,v in items.items()},
                             contrasts={a+'_'+b:compare(scores[a],scores[b]) for a,b in COMPARISONS}))
    return rows


def summarize(rows,work):
    held=[r for r in rows if r['cohort']=='test']
    byfamily={f:[r for r in held if r['family']==f] for f in sorted({r['family'] for r in held})}
    assert len(held)==64 and len(byfamily)==32
    res={}
    for a,b in COMPARISONS:
        k=a+'_'+b
        cross={}
        for direction in ('white→gray','gray→white'):
            cross[direction]=[f for f,pair in byfamily.items() if all(
                r['contrasts'][k]['direction']==direction and r['contrasts'][k]['robust'] and
                r['scores']['shape']['shape_correct'] for r in pair)]
        res[k]=dict(all_open=counts([r['contrasts'][k] for r in rows]),held=counts([r['contrasts'][k] for r in held]),
                    by_frame={str(i):counts([r['contrasts'][k] for r in held if r['frame']==i]) for i in (0,1)},
                    by_frame_order={f'{i}/{o}':counts([r['contrasts'][k] for r in held if r['frame']==i and r['order']==o])
                                    for i in (0,1) for o in ('white or gray','gray or white')},
                    robust_both_frames_with_shape=cross,nominated=any(len(fs)>=12 for fs in cross.values()))
    oldrows=[dict(family=r['family'],frame=r['frame'],arm=k,clean=s) for r in rows for k,s in r['scores'].items()]
    eligible,frames=original.screen(oldrows)
    screen=read(work/'screen.json')
    assert eligible==screen['eligible'] and frames==screen['frame_counts']
    prior=read(transfer.OUT/'conclusion.json')['results']
    assert all(res['recall_agree']['by_frame'][str(i)]['token_change']==prior[str(i)]['first_changed'] for i in (0,1))
    return dict(questions=len(oldrows),held_families=len(byfamily),contrasts=res,original_gate=dict(eligible=eligible,frames=frames),
                opposite_order_unmeasured=288,gpu_seconds=0,source_has_native_hidden=False,
                limits=['Each same-family frame used one option order only.','Complete free words and internal components missing in this capture.',
                        'The no-report and recorded-report conditions also differ in wording and length.'])


def main():
    checked_dir(OUT,96*2**20,operation='同题可错报告的全词表与选项反转核验')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if (OUT/'server-receipt.json').exists():
        readback(center,OUT,RUN,read(OUT/'server-receipt.json'))
        return
    parent,work,parents=sources(cli)
    spec,token_sha=register(cli,parent,work,parents)
    assert file_sha(MDL/'tokenizer.json')==token_sha
    tokenizer=Tokenizer.from_file(str(MDL/'tokenizer.json'))
    questions={q['case_id']:q for q in lines(work/'questions.jsonl')}
    recorded={q['case_id']:q['clean'] for q in lines(work/'case_results.jsonl')}
    assert len(questions)==len(recorded)==384
    values=decode_full(work,questions,recorded,spec['palette'],tokenizer)
    rows=panels(questions,values,spec)
    summary=summarize(rows,work)
    missing=list(prepare_opposite(questions,tokenizer))
    assert len(missing)==288
    write_questions(OUT/'case_results.jsonl',rows)
    write_questions(OUT/'missing-order-pairs.jsonl',missing)
    save(OUT/'conclusion.json',summary)
    shutil.copyfile(work/'questions.jsonl',OUT/'questions.jsonl')
    lib=HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html=(HERE/'fallible_native_flip.html').read_text(encoding='utf8').replace('/*LIB*/',lib.read_text(encoding='utf8'))
    payload=json.dumps(rows,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    (OUT/'flip-3d.html').write_text(html.replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8')).replace('__DATA__',payload),encoding='utf8')
    (OUT/'runtime.log').write_text('Verified all eight source shards, 384 native scores against original, 96 panels and 288 unmeasured exact option swaps. CPU only.\n',encoding='utf8')
    files={'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','protocol.json':'protocol',
           'centre-search.json':'reproducibility','preflight.json':'reproducibility','registration.json':'reproducibility',
           'missing-order-pairs.jsonl':'reproducibility','runtime.log':'log','flip-3d.html':'derived'}
    if (OUT/'registered-source.py').exists():
        files['registered-source.py']='script'
        save(OUT/'implementation-note.json',dict(registered=read(OUT/'protocol.json')['analysis']['code_sha256'],
            executed=file_sha(Path(__file__)),reason='Normalize tuple pairs through JSON before comparing the frozen protocol on disk. No scoring occurred before the comparison failed.'))
        files['implementation-note.json']='reproducibility'
    for p in [Path(__file__),Path(original.__file__),HERE/'fallible_native_flip.html']:
        shutil.copyfile(p,OUT/p.name)
        files[p.name]='script' if p.suffix=='.py' else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items()]))
    receipt=cli.submit(RUN,OUT/'archive-files.json','completed','全词表原值与原门逐题核对，附顺序对照材料。')
    readback(center,OUT,RUN,receipt)
    print('verified',receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
