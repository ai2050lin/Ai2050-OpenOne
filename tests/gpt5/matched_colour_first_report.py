"""Trace first colour after an unrestricted token on exact, previously opened, matched-object prompts."""
from collections import Counter,defaultdict
from pathlib import Path
from time import monotonic
from urllib.parse import urlencode
import json
import os
import shutil
import subprocess
import sys
import numpy as np
from tokenizers import Tokenizer
import object_colour_matched_routes as matched
from green_source_shape_technical import (CENTER,MDL,TOKEN_FILE,Client,Center,assert_closed,checked_dir,read,save,readback,
                                        digest,file_sha,validate_plan,write_questions,snapshot,GpuLease,bounded_engine)
from white_source_shape_field_preflight import lines

HERE=matched.HERE
OUT=matched.BASE/'matched_colour_first_report_v1'
SCRIPT=Path(__file__).resolve()
VIEW=SCRIPT.with_suffix('.html')
METHOD='matched-colour-first-report.v1'
CAP=16
LIMIT=360
OLD=('b39_colour_continuation_v1','colon_continuation_v1','neutral_colon_second_v1','b29_within_layout_v1','colon_cache_cross_v1')
RULE=dict(question='On both option-free frames of the exact 53 previously opened CoDa broad pairs, does a non-colour first token precede a reference or a different colour? Also trace reference vs the actual erroneous initial colour token on wrong-colour questions, without defining the rival from a restricted list at prediction time. No new objects, model changes, formal memory gate or causal inference.',
          reuse='Join actual full input ID sequences AND prompt on identical snapshot / tokenizer / BF16; use only unmodified native arms whose first token matches the archived unrestricted argmax. Keep divergent historical paths, historical HTTP 404s and incomplete prefixes. Reuse only compatible IDs; if two candidate paths differ within their overlapping length, reacquire. No borrowing later tokens from edited arms. First palette-token is the first single token decoding after trim/casefold to one of the eleven hues or grey; EOS or 16 emitted tokens closes the observation window. Distinguish literal token from unambiguous standalone answer, negation, later mentions and cutoffs. A first colour token already observed needs no forward solely for first colour-token timing.',
          supplement='Observe only missing or conflicting noncolour-prefix rows and original wrong-colour first-token rows needing layer fields. Reproduce the original complete 32-row batch and its width at t=1 (exact parent order). Discard all context-batch members outside the frozen target panel. For t>=2, greedy native full-sequence forward on compact groups of at most 32, no teacher forcing. Stop at EOS or 16 emitted tokens. Stop at failed first-step fidelity; require every target first ID exactly matches and max absolute discrepancy of eleven final scores <=0.05. Retain earlier archived sequence separately; individual later prefix conflicts are reported and not stitched. CPU/archive bookkeeping excluded from hard six GPU-minute subprocess limit. No concurrent model, no interventions.',
          layers='At t=1 retain actual last-prompt residual vectors hs[0..40] on resurfaced wrong-colour rows only. Use final native RMSNorm and the exact canonical target/rival token weights (reference leading-space token; rival actual wrong ID); direct lens is descriptive, final projected values audited against native logits. Report first layer where rival leads and first layer from which it leads for all remaining boundaries; preserve recrossings. These last-position projections are not a memory location. Shape/long generation not in these archives stays marked missing.',
          counts='Per frame report all 106 original questions and the 53 object pairs. Before combining, require every row has compatible first and either first named palette token or completed 16-token/EOS window; mark unresolved explicitly otherwise. Natural continuation, initial token and pair completion reported separately. No selecting only successes, no repeated rows as independent. For non-colour-first subset also classify leading punctuation/whitespace only, versus words before first colour. Context flags and capped vs naturally ended sequences remain visible.')


def search():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    result={}
    for key,term in [('method',METHOD),('q','冒号'),('q','无提示物名'),('q','自然续写'),('q','同类等长')]:
        x=cli.request('/runs?'+urlencode({key:term,'limit':100}))
        result[term]=dict(total=x['total'],runs=[[r['id'],r['plan']['title']] for r in x['items']])
    statuses={}
    for name in (*OLD,matched.OUT.name,matched.ATLAS.name):
        folder=matched.ATLAS if name==matched.ATLAS.name else matched.BASE/name
        r=read(folder/'server-receipt.json')
        try:
            live=cli.request('/runs/'+r['run_id']+'/receipt?verify=true')
            assert live['readback_verified'] and live['receipt_sha256']==r['receipt_sha256']
            status='current_verified'
        except RuntimeError as exc:
            if 'archive HTTP 404 at ' not in str(exc):raise
            status='historical_receipt_current_404'
        statuses[name]=dict(run=r['run_id'],receipt=r['receipt_sha256'],state=status)
    if not (OUT/'centre-search.json').exists():save(OUT/'centre-search.json',result|dict(sources=statuses))
    print({k:v['state'] for k,v in statuses.items()},flush=True)


RUN='matched-colour-first-report-v1'


def colour(text):
    word=text.casefold().strip()
    if word=='grey':return 'gray'
    return word if word in matched.COLORS else None


def archived_path(name,r):
    if name==OLD[0]:
        arm=r['arms'].get('native/native',{})
        if arm.get('matched') and arm.get('verified') and arm.get('branch') is not None:
            b=r['branches'][str(arm['branch'])]
            if b['ids'] and b['ids'][0]==arm['top'] and b['text']==r['baseline']:
                return b['ids'],b['ended']
    elif name==OLD[1]:
        native=r.get('arms',{}).get('native')
        if r['first_verified'] and native and r['checks'].get('second') and r['checks'].get('prefix'):
            return [r['first']]+native['ids'],native['eos']
    elif name==OLD[2]:
        if r['measured'] and (r.get('first_calibration') or {}).get('ok') and r.get('second'):
            return [r['first'],r['second']['top']],False
    elif name==OLD[3]:
        if r['checks'].get('first') and r['checks'].get('parent_second') and r['second']:
            return [r['first'],r['second'][0]],False
    elif name==OLD[4] and r['first_verified'] and r['checks'].get('normal_second') and r['checks'].get('archive_prefix'):
        for c in r['cells']:
            if c['cache']=='native' and 'native' in c['sources'] and c['word']==r['ids'][0]:
                return [r['first'],c['word'],c['top'][0]],False
    return None


def roster(tok):
    freeze=read(matched.OUT/'material-freeze.json')
    items={r['key']:r for r in freeze['items']}
    original={r['case_id']:r for r in lines(matched.OUT/'questions.jsonl')}
    values={r['id']:r for r in lines(matched.OUT/'native-values.jsonl')}
    rows=[]
    for pair,keys in enumerate(freeze['panels']['human_broad']['pairs']):
        for key in keys:
            obj=items[key]
            for frame,cid in enumerate(obj['ids']):
                q=original[cid];v=values[cid]
                assert tok.encode(q['prompt'],add_special_tokens=False).ids==q['input_ids'] and q['prompt']==v['prompt']
                assert tok.decode([v['top']])==v['word']
                rows.append(dict(case_id=cid,noun=obj['noun'],frame=frame,pair=pair,reference=obj['colour'],
                    prompt=q['prompt'],input_ids=q['input_ids'],first=v['top'],word=v['word'],scores=v['scores']))
    assert len(rows)==len({r['case_id'] for r in rows})==212
    return rows


def prepare():
    client=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    assert not (OUT/'registration.json').exists()
    search_record=read(OUT/'centre-search.json')
    assert search_record[METHOD]['total']==0 and not client.request('/runs?method='+METHOD+'&limit=1')['total']
    plan=read(matched.ATLAS/'protocol.json');acq=plan['acquisition']
    assert snapshot(MDL)==acq['model_snapshot'] and file_sha(MDL/'tokenizer.json')==acq['tokenizer_sha256']
    deps={}
    verify=matched.native.branch.old.base.parent
    for folder,names in [(matched.ATLAS,['test.py','protocol.json','questions.jsonl','case_results.jsonl']),
                         (matched.OUT,['material-freeze.json','questions.jsonl','native-values.jsonl'])]:
        deps[folder.name]=verify(client,folder,names)
    tok=Tokenizer.from_file(str(MDL/'tokenizer.json'));rows=roster(tok)
    inputs={(r['prompt'],tuple(r['input_ids'])):r for r in rows}
    histories=defaultdict(list);rejected=[]
    for name in OLD:
        folder=matched.BASE/name
        receipt=read(folder/'server-receipt.json');hashes={f['name']:f['sha256'] for f in receipt['artifacts']}
        assert all(file_sha(folder/n)==hashes[n] for n in ('protocol.json','case_results.jsonl'))
        ctrl=read(folder/'protocol.json')['acquisition']
        assert all(ctrl[k]==acq[k] for k in ['model_snapshot','tokenizer_sha256','precision'])
        deps[name]=search_record['sources'][name]|dict(results=hashes['case_results.jsonl'],protocol=hashes['protocol.json'])
        for old in lines(folder/'case_results.jsonl'):
            q=inputs.get((old['prompt'],tuple(old['input_ids'])))
            if not q:continue
            path=archived_path(name,old)
            if not path or path[0][0]!=q['first']:
                rejected.append(dict(case_id=q['case_id'],old_id=old['case_id'],source=name,reason='native verification missing or initial token differs'))
                continue
            seq,end=path
            histories[q['case_id']].append(dict(source=name,old_id=old['case_id'],ids=seq[:CAP],ended=bool(end and len(seq)<=CAP)))
    selection={}
    for r in rows:
        cid=r['case_id'];paths=histories[cid]
        longest=max(paths,key=lambda p:len(p['ids']),default=dict(ids=[r['first']],ended=False,source=matched.OUT.name))
        conflict=any(longest['ids'][:len(p['ids'])]!=p['ids'] or (p['ended'] and len(p['ids'])<len(longest['ids'])) for p in paths)
        first_hue=colour(r['word']);known=any(colour(tok.decode([i])) for i in longest['ids'])
        selection[cid]=dict(paths=paths,best=longest,conflict=conflict,
            decode=first_hue is None and (conflict or not (known or longest['ended'] or len(longest['ids'])>=CAP)),
            layers=first_hue is not None and first_hue!=r['reference'])
    write_questions(OUT/'questions.jsonl',rows)
    save(OUT/'material-freeze.json',dict(selection=selection,rejected=rejected,dependencies=deps))
    sha=file_sha(OUT/'questions.jsonl');code=file_sha(SCRIPT)
    selection_spec=dict(rules=RULE,cap=CAP,gpu_limit_seconds=LIMIT,source_files=deps,selection_sha=file_sha(OUT/'material-freeze.json'),
                        search_sha=file_sha(OUT/'centre-search.json'),view_sha=file_sha(VIEW),choices=plan['analysis']['selection']['choices'],
                        code_dependencies={p.name:file_sha(p) for p in [HERE/'c022_bounded_bf16_reader.py',HERE.parent/'glm5/kv_bf_q14.py',HERE/'green_source_shape_technical.py']})
    plan.update(title='同类物名无选项续写的首个颜色词与错色原题的逐层读出',objective=RULE['question'],principle=RULE['reuse'],
        criteria=RULE['supplement']+' '+RULE['counts'],hypothesis='Some noncolour first tokens introduce a matching colour; on wrong-colour starts, a lens can favour the eventual winner at different depths.',
        alternatives='Formatting, competition between colour terms, mentions within other statements and late position effects.',
        entrypoint_sha256=code,execution_args=['worker'],
        dataset=plan['dataset']|dict(id=RUN,revision='v1',case_count=len(rows),questions_file_sha256=sha,content_sha256=sha,
                split_manifest_sha256=digest(sorted(selection)),exposure='All previously opened exact CoDa prompts from 53 original object pairs.'),
        acquisition=acq|dict(code_sha256=code,entrypoint_sha256=code,questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in rows]),
            generation=dict(first='original atlas groups of 32',max_new_tokens=CAP,greedy=True,missing_prefixes_only=True),
            capture=dict(layers=list(range(40)),readouts=['last prompt token'],boundary='hs0..40 only when native unrestricted first token names another colour')),
        analysis=dict(method_version=METHOD,selection=selection_spec,code_sha256=code,scoring_sha256=digest(RULE),
            required_artifact_roles=['questions','case_results','results','log','protocol','script','reproducibility']))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    check=client.preflight(plan);save(OUT/'preflight.json',check)
    reg=client.start(check,RUN,'new_acquisition','复用五份自然前缀，补同题缺失续写和实际错色首词的原生逐层残差。','')
    assert reg['plan_sha']==digest(plan)
    save(OUT/'registration.json',reg)
    print(dict(rows=len(rows),decode=sum(v['decode'] for v in selection.values()),layer=sum(v['layers'] for v in selection.values())),flush=True)


def worker():
    import torch as t
    from green_source_shape_technical import block
    sys.path.insert(0,str(HERE.parent/'glm5'))
    from kv_bf_q14 import Engine
    from long_color_binding import progress
    print('Starting original-batch first-step verification.',flush=True)
    plan=read(OUT/'protocol.json')
    assert read(OUT/'registration.json')['plan_sha']==digest(plan)
    assert file_sha(SCRIPT)==plan['entrypoint_sha256']
    spec=plan['analysis']['selection']
    assert file_sha(OUT/'material-freeze.json')==spec['selection_sha'] and file_sha(OUT/'questions.jsonl')==plan['dataset']['questions_file_sha256']
    qs={q['case_id']:q for q in lines(OUT/'questions.jsonl')}
    select=read(OUT/'material-freeze.json')['selection']
    decode=[cid for cid in qs if select[cid]['decode']]
    target=[cid for cid in qs if select[cid]['layers']]
    needed=set(decode+target)
    history=lines(matched.ATLAS/'questions.jsonl')
    assert file_sha(matched.ATLAS/'questions.jsonl')==next(x['sha256'] for x in read(matched.ATLAS/'server-receipt.json')['artifacts'] if x['name']=='questions.jsonl')
    choice=spec['choices']
    snapshots={cid:[] for cid in target};lens={}
    new={cid:[] for cid in decode};ends=set();checks={};start=monotonic()
    with GpuLease(),t.inference_mode():
        assert t.cuda.is_available() and t.cuda.is_bf16_supported()
        m=bounded_engine(Engine)()
        try:
            eos=m.model.generation_config.eos_token_id
            eos={eos} if isinstance(eos,int) else set(eos)
            for step in range(CAP):
                if step==0:
                    batches=[history[i:i+32] for i in range(0,len(history),32)]
                    batches=[b for b in batches if any(q['case_id'] in needed for q in b)]
                else:
                    active=[qs[cid] for cid in decode if cid not in ends]
                    batches=[active[i:i+32] for i in range(0,len(active),32)]
                if not batches:break
                chunks=[]
                for batch in batches:
                    ids=[q['case_id'] for q in batch]
                    seq=[q['input_ids']+(new[q['case_id']] if step else []) for q in batch]
                    width=max(map(len,seq));pads=[width-len(s) for s in seq]
                    x=t.tensor([[m.tok.pad_token_id]*p+s for p,s in zip(pads,seq)],device='cuda')
                    valid=t.arange(width,device='cuda')[None]>=t.tensor(pads,device='cuda')[:,None]
                    pos=(valid.cumsum(-1)-1).masked_fill(~valid,0)
                    mask=valid[:,None,None,:]&t.ones(width,width,device='cuda',dtype=t.bool).tril()
                    h=m.decoder.embed_tokens(x).cpu()
                    keep=[(j,cid) for j,cid in enumerate(ids) if step==0 and cid in snapshots]
                    for j,cid in keep:snapshots[cid].append(h[j,-1].clone())
                    chunks.append([ids,h,pos,mask,keep])
                for b in range(40):
                    with m.block(b) as layer:
                        for ch in chunks:
                            y,_=block(m,layer,ch[1].cuda(),ch[3],ch[2])
                            ch[1]=y.cpu()
                            for j,cid in ch[4]:snapshots[cid].append(ch[1][j,-1].clone())
                    if b in (0,19,39):progress(f'native emission {step+1}/{CAP}, {len(batches)} batches',b+1,40,start,m)
                for ids,h,_,_,_ in chunks:
                    logit=m.logits(h[:,-1].cuda());winner=logit.argmax(-1).tolist()
                    if step==0:
                        groups=t.stack([logit[:,index].float().logsumexp(-1) for index in choice],-1).cpu().numpy()
                        for j,cid in enumerate(ids):
                            if cid not in needed:continue
                            q=qs[cid];err=float(np.max(np.abs(groups[j]-q['scores'])))
                            checks[cid]=dict(top=winner[j],match=winner[j]==q['first'],group_error=err,scores=groups[j].tolist())
                            if cid in snapshots:
                                ref=m.tok.encode(' '+q['reference'],add_special_tokens=False)
                                assert len(ref)==1
                                vectors=t.stack(snapshots[cid]).cuda()
                                logits=m.logits(vectors)[:,[ref[0],q['first']]].float().cpu().numpy()
                                native=logit[j,[ref[0],q['first']]].float().tolist()
                                lens[cid]=dict(reference_id=ref[0],rival_id=q['first'],values=logits.tolist(),native=native,
                                    max_final_drift=float(np.max(np.abs(logits[-1]-native))))
                    for j,cid in enumerate(ids):
                        if cid in new:
                            new[cid].append(winner[j])
                            if winner[j] in eos:ends.add(cid)
                save(OUT/'new-traces.json',dict(paths=new,ended=sorted(ends),step=step+1))
                if step==0:
                    passed=set(checks)==needed and all(c['match'] and c['group_error']<=.05 for c in checks.values())
                    save(OUT/'calibration.json',dict(passed=passed,checks=checks))
                    save(OUT/'layers.json',lens)
                    if target:
                        fields=t.stack([t.stack(snapshots[c]) for c in target]).contiguous().view(t.uint16).numpy()
                        np.savez_compressed(OUT/'last-position-bf16.npz',ids=np.array(target),fields=fields)
                    if not passed:break
        finally:m.close()


def execute():
    assert not (OUT/'worker.log').exists(), 'A worker was already launched; inspect its retained state.'
    checked_dir(OUT,2*2**30,operation='无选项错色与原题续写')
    with (OUT/'worker.log').open('x',encoding='utf8') as f:
        start=monotonic()
        try:
            code=subprocess.run([sys.executable,'-B','-u','-X','utf8',str(SCRIPT),'worker'],timeout=LIMIT,stdout=f,stderr=subprocess.STDOUT).returncode
        except subprocess.TimeoutExpired:code='timeout'
    save(OUT/'worker-status.json',dict(code=code,wall_seconds=monotonic()-start,budget_seconds=LIMIT))


def score():
    qs=lines(OUT/'questions.jsonl');selection=read(OUT/'material-freeze.json')['selection']
    load=lambda name,default:read(OUT/name) if (OUT/name).exists() else default
    tech=load('calibration.json',dict(passed=False));status=read(OUT/'worker-status.json')
    traces=load('new-traces.json',dict(paths={},ended=[]))
    lens=load('layers.json',{});tok=Tokenizer.from_file(str(MDL/'tokenizer.json'));rows=[]
    for q in qs:
        cid=q['case_id'];sel=selection[cid];past=sel['best']
        gpu=traces['paths'].get(cid,[])
        use_gpu=bool(gpu and tech['passed'] and sel['decode'])
        ids=gpu if use_gpu else past['ids'];ended=(cid in traces['ended']) if use_gpu else past['ended']
        disputed=sel['conflict'] and not use_gpu
        words=[tok.decode([i],skip_special_tokens=False) for i in ids]
        found=next((i for i,w in enumerate(words) if colour(w)),None)
        terminal=ended or len(ids)==CAP
        hue=None if found is None else colour(words[found])
        outcome='missing' if disputed or (hue is None and not terminal) else ('none_in_window' if hue is None else ('reference' if hue==q['reference'] else 'other'))
        prefix=None if found is None else tok.decode(ids[:found],skip_special_tokens=False)
        context='missing' if found is None else ('initial' if found==0 else ('lexical_prefix' if any(c.isalnum() for c in prefix) else 'punctuation_or_space'))
        layer=lens.get(cid);summary=None
        if layer and tech['passed']:
            margin=np.subtract(*np.array(layer['values']).T)
            if margin[-1]<0 and layer['max_final_drift']<=.05:
                lead=np.flatnonzero(margin<0)
                last=np.flatnonzero(margin>=0)
                summary=dict(first=int(lead[0]),sustained=int(last[-1]+1 if len(last) else 0),crossings=int(np.sum(np.diff(margin<0)!=0)))
        mismatch=[p['source'] for p in sel['paths'] if gpu and p['ids'][:min(len(gpu),len(p['ids']))]!=gpu[:min(len(gpu),len(p['ids']))]]
        rows.append(q|dict(ids=ids,pieces=words,text=tok.decode(ids,skip_special_tokens=False),ended=ended,capped=len(ids)==CAP and not ended,
            outcome=outcome,first_colour=hue,colour_step=None if found is None else found+1,prefix=prefix,context=context,
            source='native_supplement' if use_gpu else past['source'],disputed=disputed,disagrees_with_history=mismatch,
            wrong_first=sel['layers'],layer=layer,lead=summary,
            missing_reason='first-step calibration or acquisition incomplete' if sel['layers'] and not (tech['passed'] and layer) else
              ('prefix conflict' if disputed else ('only partial native prefix' if outcome=='missing' else None))))
    def count(rs):return dict(Counter(r['outcome'] for r in rs))
    frames=[]
    for frame in (0,1):
        batch=[r for r in rows if r['frame']==frame];nc=[r for r in batch if colour(r['word']) is None]
        pairs=defaultdict(list)
        for r in batch:pairs[r['pair']].append(r)
        assert len(pairs)==53 and all(len(p)==2 for p in pairs.values())
        frames.append(dict(n=len(batch),first_match=sum(colour(r['word'])==r['reference'] for r in batch),
            other_first=sum(r['wrong_first'] for r in batch),noncolour=len(nc),after_noncolour=count(nc),all_outcomes=count(batch),
            prefix_types=dict(Counter(r['context'] for r in nc)),initial_both=sum(all(colour(r['word'])==r['reference'] for r in p) for p in pairs.values()),
            earliest_both=sum(all(r['outcome']=='reference' for r in p) for p in pairs.values())))
    leads=[r['lead'] for r in rows if r['lead']]
    summary=dict(frames=frames,archive_input_questions=len(rows),wrong_first=sum(r['wrong_first'] for r in rows),
        confirmed_lens=len(leads),sustained=dict(sorted(Counter(l['sustained'] for l in leads).items())),
        recrossed=sum(l['sustained']>l['first'] for l in leads),history_match=sum(bool(s['paths']) for s in selection.values()),
        history_conflicts=sum(s['conflict'] for s in selection.values()),needs_decode=sum(s['decode'] for s in selection.values()),
        missing=sum(r['outcome']=='missing' for r in rows),technical=tech['passed'],worker=status,
        historical_disagreement=sum(bool(r['disagrees_with_history']) for r in rows),evidence='Opened panels only; an exact palette token may be negated or followed by a qualification; lens is observational. No independent family or shape control or intervention.')
    write_questions(OUT/'case_results.jsonl',rows);save(OUT/'conclusion.json',summary)
    library=HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    template=VIEW.read_text(encoding='utf8').replace('/*LIB*/',library.read_text(encoding='utf8')).replace('__LICENSE__',(library.parent.parent/'LICENSE').read_text(encoding='utf8'))
    (OUT/'first-report-3d.html').write_text(template.replace('__DATA__',json.dumps(rows,ensure_ascii=False,allow_nan=False).replace('</','<\\/')),encoding='utf8')
    print(summary,flush=True)


def archive():
    s=read(OUT/'conclusion.json');assert not read(OUT/'browser-check.json')['errors']
    files={'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','protocol.json':'protocol','worker.log':'log',
           'first-report-3d.html':'derived','material-freeze.json':'reproducibility','browser-check.json':'reproducibility'}
    for name in ['centre-search.json','preflight.json','registration.json','worker-status.json','new-traces.json','calibration.json','layers.json','last-position-bf16.npz']:
        if (OUT/name).exists():files[name]='native_field' if name.endswith('.npz') else 'reproducibility'
    for path in (SCRIPT,VIEW):
        shutil.copyfile(path,OUT/path.name);files[path.name]='script' if path==SCRIPT else 'reproducibility'
    manifest=OUT/'archive-files.json'
    save(manifest,dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items()]))
    client=Client(CENTER,token_file=TOKEN_FILE);center=Center(CENTER,TOKEN_FILE);assert_closed(center)
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else client.submit(RUN,manifest,
        'completed' if s['technical'] and not s['missing'] and not s['worker']['code'] else 'interrupted',
        '复核同类物对的自然首个色词和错色首步的逐层投影，保留反例与缺测。')
    readback(center,OUT,RUN,receipt);print('Verified',len(receipt['artifacts']),flush=True)


if __name__=='__main__':
    checked_dir(OUT,240*2**20,operation='首个色词与实际错色逐层审计')
    {'search':search,'prepare':prepare,'execute':execute,'worker':worker,'score':score,'archive':archive}[sys.argv[1]]()
