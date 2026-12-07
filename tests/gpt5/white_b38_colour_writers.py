"""Reuse BF16 white recall/copy/foil/shape records to trace the fruit-derived B38 coordinates."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import shutil
from time import monotonic

import numpy as np
from scipy.special import expit
from scipy.stats import binomtest, rankdata
from threadpoolctl import threadpool_limits

import plant_colour_coordinate_replay as fruit
import plant_colour_coordinate_transfer as sparse
import white_source_shape_field_calibration as pilot
import white_source_shape_field_discovery as white
from green_source_shape_technical import (
    CENTER, TOKEN_FILE, Center, Client, assert_closed, checked_dir, digest, file_sha, read,
    readback, save, validate_plan, write_questions,
)
from white_source_shape_field_preflight import lines

HERE = Path(__file__).resolve().parent
OUT = HERE/'result/white_b38_colour_writers_v1'
RUN = 'white-b38-colour-writers-v1'
METHOD = 'white-b38-colour-writers.v1'
SITES = ('name', 'attribute', 'answer')
MASKS = ('629', 'other31', 'all32')
ARMS = ('recall', 'copy', 'shape', 'foil')
VERIFY = sparse.late.parent.earlier.verify
RULE = (
    'No GPU. Replay the archived B38 before/after residual at the three actual positions of all 384 open white '
    'questions. Lock the fruit-derived native coordinates in discovery order; compare coordinate 629, the other '
    '31, and all 32 with old state and 32 matched controls using aligned slots of the existing fruit freeze. '
    'Only all32 at answer is a primary cross-task transfer (each arm requires >=10% mean MAE gain over both '
    'baselines and exact one-sided signs adjusted x16 <=.05 in each frame, on all 48 families). Others are '
    'descriptive; matching quality was established on fruit for whole groups only. Test excess all32 absolute '
    'MAE gain of recall over copy and shape in same-output recall/copy families, both frames separately, mean '
    'gain difference >=10% of mean recall no-update error and paired sign p*4<=.05, n>=12. Include foil and '
    'all three positions with per-row numbers. Shape accuracy not validated by a noncolour response. '
    'Study B38 native MLP writes into 629 at the answer position using input activation A_i and down weight '
    'W[629,i]. Target is sum of (A_recall-A_copy)*W across all 17408 units for pairs whose first token matches '
    'and whose complete responses are both white. Split 48 families by sha256 of family id with fixed salt '
    'b38-white-1, first 16 for selecting writers, remaining 32 for transfer, separate from original fruit '
    'discovery. Within training, average frames per family; rank by signed alignment contribution_i * target '
    'averaged over paired training families. Freeze top positive 8 and 32, plus 32 matched sets at each budget '
    'by same sign of output weight, nearest normalized ranks of activation RMS (over recall/copy), RMS of paired '
    'activation change and absolute 629 output weight. Mean absolute rank mismatch per group/feature <=.05. '
    'Train with >=8 matched families; evaluate at least 12 unseen-within-this-split families per frame, require '
    '>=10% MAE reduction vs zero and matched median, exact non-tie sign p*8<=.05 for all four comparisons. '
    'Save every per-unit weight/activation product of the frozen writers at evaluation, compare their gate '
    'and up terms by a symmetric midpoint split of SiLU(G)*U, keep BF16 product discrepancy. Report global '
    'native block-delta minus full MLP dot product as attention plus numerical remainder, without a separate '
    'head or a causal interpretation. Fields from previously opened material, native stored BF16, dot products '
    'recomputed FP64. No sealed materials, zero forecast of unseen activations claimed.'
)


def paired(error, baseline, multiplier):
    diff = baseline-error
    valid = abs(diff)>1e-12
    n = int(valid.sum())
    wins = int((diff[valid]>0).sum())
    p = min(1., multiplier*binomtest(wins,n,.5,alternative='greater').pvalue) if n else 1.
    gain = 1-error.mean()/baseline.mean() if baseline.mean()>1e-12 else None
    return dict(n=len(error),wins=wins,non_ties=n,corrected_p=p,gain=gain,mae=float(error.mean()),
                base=float(baseline.mean()),passed=bool(gain is not None and gain>=.1 and p<=.05))


def inputs(client):
    rows = read(white.OUT/'case_results.json')
    shards = sorted({r['artifact'] for r in rows if 'artifact' in r})
    assert len(shards)==23 and read(white.OUT/'conclusion.json')['passed']
    proof = {
        'white': VERIFY(client,white.OUT,white.RUN,['protocol.json','questions.jsonl','case_results.json','conclusion.json',*shards]),
        'pilot': VERIFY(client,pilot.OUT,pilot.RUN,['native-00.npz','questions.jsonl','protocol.json']),
        'fruit': VERIFY(client,fruit.OUT,fruit.RUN,['candidate-freeze.json','conclusion.json','protocol.json']),
        'palette': VERIFY(client,sparse.late.OUT,sparse.late.RUN,['protocol.json']),
    }
    wp = read(white.OUT/'protocol.json')['acquisition']
    for p in (fruit.OUT, pilot.OUT, sparse.late.OUT):
        other = read(p/'protocol.json')['acquisition']
        assert all(other[k]==wp[k] for k in ('model_snapshot','tokenizer_sha256','precision'))
    return proof


def native(qs, log):
    local = sparse.late.parent.organ.parent.layers.local
    # The original exact palette lives with the acquisition, not the derived fruit plan.
    raw = sparse.late.name_archive.study.OUT/'protocol.json'
    choices = read(raw)['analysis']['selection']['choices']
    assert digest(choices)==read(OUT/'protocol.json')['analysis']['selection']['palette_hash']
    tids = sorted(set(sum(choices,[])))
    groups = [[tids.index(t) for t in g] for g in choices]
    weights = local.matrix('lm_head.weight',tids)*local.matrix('model.norm.weight')
    down = local.matrix('model.layers.38.mlp.down_proj.weight',[629])[0]
    eps = read(sparse.late.parent.organ.parent.MDL/'config.json')['rms_norm_eps']
    frozen = read(fruit.OUT/'candidate-freeze.json')['candidate_sets']['38']['32']
    assert frozen['coords'][0]==629 and frozen['matched']
    reg = {q['case_id']:i for i,q in enumerate(qs)}
    grouped = defaultdict(list)
    for r in read(white.OUT/'case_results.json'):
        path = white.OUT/r['artifact'] if 'artifact' in r else pilot.OUT/r['parent_native_values']['name']
        grouped[path].append((r['artifact_row'],reg[r['case_id']]))
    assert sum(map(len,grouped.values()))==len(reg)==384 and len(grouped)==24
    arrays = {k:np.empty((len(qs),len(down)),dtype='f4') for k in ('a','g','u')}
    results = [None]*len(qs)
    masks = [frozen['coords'][:1],frozen['coords'][1:],frozen['coords']]
    controls = [[g[:1] for g in frozen['controls']],[g[1:] for g in frozen['controls']],frozen['controls']]
    start = monotonic()
    for step,(path,entries) in enumerate(grouped.items(),1):
        entries.sort()
        ids = [i for _,i in entries]
        with np.load(path,allow_pickle=False) as f:
            assert f['ids'].tolist()==[qs[i]['case_id'] for i in ids]
            hs = local.unpack(f['residual'][:,38:40])
            assert hs.shape==(len(ids),2,3,5120)
            for k in arrays:
                arrays[k][ids] = local.unpack(f[k][:,38,2])
        h = hs[:,0].reshape(-1,5120)
        change = hs[:,1].reshape(-1,5120)-h
        hnorm = (h*h).mean(1,keepdims=True)
        proj = h@weights.T
        old = sparse.groupscores(h,weights,groups,eps)
        new = sparse.groupscores(h+change,weights,groups,eps)
        def mixed(mask):
            return sparse.sparse_score(h,change,hnorm,proj,mask,weights,groups,eps)
        partial = [mixed(mask) for mask in masks]
        direct = h.copy()
        direct[:,masks[-1]]+=change[:,masks[-1]]
        np.testing.assert_allclose(partial[-1],sparse.groupscores(direct,weights,groups,eps),atol=1e-9,rtol=0)
        control_error = [np.median([abs(mixed(c)-new).mean(1) for c in subsets],axis=0) for subsets in controls]
        block = change[:,629].reshape(-1,3)
        for j,idx in enumerate(ids):
            q = qs[idx]
            r = {k:q[k] for k in ('case_id','family_id','noun','frame','arm','prompt','archived_output','original_first','token_sites','behavior_qualified_family')}
            r['token_ids'] = [q['input_ids'][k] for k in q['token_sites']]
            r['sites']={}
            for s,site in enumerate(SITES):
                n = 3*j+s
                r['sites'][site] = dict(old=old[n].tolist(),new=new[n].tolist(),no_update=float(abs(new[n]-old[n]).mean()),
                    block_delta_629=float(block[j,s]),masks={k:dict(scores=v[n].tolist(),error=float(abs(v[n]-new[n]).mean()),
                    matched=float(rand[n])) for k,v,rand in zip(MASKS,partial,control_error)})
            total = float(arrays['a'][idx].astype('d')@down)
            r['full_mlp_629'] = total
            r['other_write_and_rounding'] = float(block[j,2]-total)
            results[idx] = r
        elapsed = monotonic()-start
        log(f'白色原生分片 {step}/24，已用 {elapsed:.1f}s，预计剩余 {elapsed*(24-step)/step:.1f}s')
    assert all(r is not None for r in results)
    return arrays,down,results


def select_writers(diff, total, activations, down):
    scores = (diff*down*total[:,None]).mean(0)
    order = np.lexsort((np.arange(len(down)),-scores))
    features = np.stack([np.sqrt((activations**2).mean(0)),np.sqrt((diff**2).mean(0)),abs(down)],axis=1)
    ranks = rankdata(features,axis=0)/len(down)
    rng = np.random.default_rng(3728)
    result = {}
    for k in (8,32):
        selected = order[:k]
        assert scores[selected[-1]]>0
        pool = np.setdiff1d(np.arange(len(down)),selected)
        neighbors = []
        for i in selected:
            same = pool[np.sign(down[pool])==np.sign(down[i])]
            dist = ((ranks[same]-ranks[i])**2).sum(1)
            neighbors.append(same[np.lexsort((same,dist))[:k+8]])
        controls,distances = [],[]
        for _ in range(32):
            chosen = []
            for near in neighbors:
                chosen.append(int(rng.choice([i for i in near if i not in chosen][:8])))
            controls.append(chosen)
            distances.append(abs(ranks[selected]-ranks[chosen]).mean(0).tolist())
        result[str(k)] = dict(indices=selected.tolist(),weights=down[selected].tolist(),discovery_score=scores[selected].tolist(),
                              controls=controls,matched=bool(np.max(distances)<=.05),rank_gaps=distances)
    return result


def analyse(qs,arrays,down,rows,split):
    index = {(q['family_id'],q['frame'],q['arm']):i for i,q in enumerate(qs)}
    assert len(qs)==len(index)==384
    meta = {name:set(ids) for name,ids in split.items()}
    panel = {}
    for site in SITES:
        for arm in ARMS:
            for frame in (0,1):
                data = [r['sites'][site] for r in rows if r['arm']==arm and r['frame']==frame]
                assert len(data)==48
                for k in MASKS:
                    er=np.array([d['masks'][k]['error'] for d in data])
                    c=paired(er,np.array([d['no_update'] for d in data]),16)
                    m=paired(er,np.array([d['masks'][k]['matched'] for d in data]),16)
                    panel[f'{site}/{arm}/{frame}/{k}']=dict(old=c,random=m,passed=c['passed'] and m['passed'])
    pairs=[]
    for g in sorted(meta['fit']|meta['test']):
        for f in (0,1):
            a,b=[index[g,f,k] for k in ('recall','copy')]
            ok=all(qs[i]['archived_output'].strip().lower()=='white' for i in (a,b)) and qs[a]['original_first']==qs[b]['original_first']
            pairs.append(dict(family=g,frame=f,recall=a,copy=b,shape=index[g,f,'shape'],eligible=ok,
                              split='fit' if g in meta['fit'] else 'test'))
    specific={}
    for arm in ('copy','shape'):
        for f in (0,1):
            subset=[p for p in pairs if p['eligible'] and p['frame']==f]
            def errors(role):
                vals=[rows[p[role]]['sites']['answer'] for p in subset]
                return np.array([v['no_update'] for v in vals]),np.array([v['masks']['all32']['error'] for v in vals])
            base,er=errors('recall')
            cb,ce=errors(arm)
            d=(base-er)-(cb-ce)
            stat=paired(np.zeros_like(d),d,4)
            effect=float(d.mean()/base.mean())
            specific[f'{arm}/{f}']=dict(n=len(d),excess_fraction=effect,corrected_p=stat['corrected_p'],
                passed=bool(len(d)>=12 and effect>=.1 and stat['corrected_p']<=.05))
    fit=[p for p in pairs if p['eligible'] and p['split']=='fit']
    groups=sorted(set(p['family'] for p in fit))
    assert len(groups)>=8
    activation=arrays['a'].astype('d')
    d_by_family=np.stack([np.mean([activation[p['recall']]-activation[p['copy']] for p in fit if p['family']==g],axis=0) for g in groups])
    training_rows=[p[x] for p in fit for x in ('recall','copy')]
    masks=select_writers(d_by_family,d_by_family@down,activation[training_rows],down)
    frozen=dict(fit=split['fit'],test=split['test'],eligible_fit=groups,masks=masks)
    if (OUT/'writer-freeze.json').exists(): assert read(OUT/'writer-freeze.json')==frozen
    else: save(OUT/'writer-freeze.json',frozen)
    results={}
    for k,m in masks.items():
        units=np.array(m['indices'])
        for p in pairs:
            a,b=p['recall'],p['copy']
            diff=activation[a]-activation[b]
            total=float(diff@down)
            assert abs(rows[a]['full_mlp_629']-rows[b]['full_mlp_629']-total)<1e-8
            contrib=diff[units]*down[units]
            g0,g1=arrays['g'][[b,a]][:,units].astype('d')
            u0,u1=arrays['u'][[b,a]][:,units].astype('d')
            t0,t1=g0*expit(g0),g1*expit(g1)
            gate=(t1-t0)*(u0+u1)*.5*down[units]
            up=(u1-u0)*(t0+t1)*.5*down[units]
            controls=[float(diff[c]@down[c]) for c in m['controls']]
            p['target']=total
            p['real_block_difference']=rows[a]['sites']['answer']['block_delta_629']-rows[b]['sites']['answer']['block_delta_629']
            p.setdefault('masks',{})[k]=dict(subset=float(contrib.sum()),error=abs(float(contrib.sum())-total),
                random=float(np.median(abs(np.array(controls)-total))),per_unit=contrib.tolist(),
                gate=gate.tolist(),up=up.tolist(),rounding=(contrib-gate-up).tolist())
        for f in (0,1):
            subset=[p for p in pairs if p['eligible'] and p['split']=='test' and p['frame']==f]
            er=np.array([p['masks'][k]['error'] for p in subset])
            t=paired(er,abs(np.array([p['target'] for p in subset])),8)
            c=paired(er,np.array([p['masks'][k]['random'] for p in subset]),8)
            results[f'{k}/{f}']=dict(zero=t,random=c,matched=m['matched'],passed=bool(len(subset)>=12 and m['matched'] and t['passed'] and c['passed']))
    colour=list(sparse.late.parent.organ.parent.layers.COLORS)
    summary=dict(cases=len(rows),families=48,sites=SITES,transfer=panel,recall_specific=specific,writer_gate=results,
                 matched_white_pairs=sum(p['eligible'] for p in pairs),fit_families=len(groups),gpu_seconds=0)
    save(OUT/'conclusion.json',summary)
    write_questions(OUT/'case_results.jsonl',rows)
    write_questions(OUT/'source-pairs.jsonl',pairs)
    # Each point opens the measured colour scores and B38 unit writes for exactly this family/frame.
    template=(HERE/'white_b38_writers.html').read_text(encoding='utf-8')
    lib=HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    payload=json.dumps(dict(rows=rows,pairs=pairs,units=masks['32']['indices'],colors=colour),separators=(',',':'))
    page=template.replace('/*LIB*/',lib.read_text(encoding='utf-8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf-8'))
    (OUT/'writers-3d.html').write_text(page.replace('__DATA__',payload.replace('</','<\\/')),encoding='utf-8')


def main():
    checked_dir(OUT,144*2**20,operation='白色原题的 B38 残差与 MLP 定位')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if (OUT/'server-receipt.json').exists():
        readback(center,OUT,RUN,read(OUT/'server-receipt.json'))
        return
    assert read(OUT/'centre-search.json')[METHOD]['total']==0
    proof=inputs(cli)
    qs=lines(white.OUT/'questions.jsonl')
    families=sorted({q['family_id'] for q in qs},key=lambda g:sha256(('b38-white-1'+g).encode()).hexdigest())
    split=dict(fit=families[:16],test=families[16:])
    assert len(families)==48
    paths=[Path(__file__),HERE/'white_b38_writers.html',Path(sparse.__file__)]
    deps={p.name:file_sha(p) for p in paths}
    palette_path=sparse.late.name_archive.study.OUT/'protocol.json'
    loc=read(sparse.late.name_archive.study.OUT/'run-location.json')
    rec=cli.request('/runs/'+loc['run_id']+'/receipt?verify=true')
    # The prepared plan and the native acquisition both specify exactly the same choices.
    acq_path=Path(read(Path(loc['record'])/'review.json')['scratch'])/'protocol.json'
    assert rec['readback_verified'] and file_sha(acq_path)==next(a['sha256'] for a in rec['artifacts'] if a['name']=='protocol.json')
    palette=read(palette_path)['analysis']['selection']['choices']
    assert palette==read(acq_path)['analysis']['selection']['choices']
    spec=dict(rule=RULE,parents=proof,palette_receipt=rec['receipt_sha256'],palette_hash=digest(palette),
              fruit_coordinates=file_sha(fruit.OUT/'candidate-freeze.json'),split=split,code=deps)
    if not (OUT/'registration.json').exists():
        plan=read(white.OUT/'protocol.json')
        plan.update(title='B38 果色坐标在白色回忆、抄写、问形状的复用与实际 MLP 写入',
            hypothesis='B38 fruit residual coordinates and selected native MLP writers transfer to open white recall/copy contrasts.',
            principle='Recompute native coordinate updates, matched readouts and MLP down-projection of the measured BF16 activations.',
            objective=RULE,criteria=RULE,alternatives='Late shared output preference, nonspecific high-energy writes, numerical and attention remainder.',
            analysis=dict(method_version=METHOD,code_sha256=digest(deps),scoring_sha256=digest(spec),selection=spec,
                          required_artifact_roles=['questions','case_results','results','script','log','protocol','reproducibility']))
        validate_plan(plan)
        check=cli.preflight(plan)
        assert any(v['run_id']==white.RUN and 'same_acquisition_key' in v['reasons'] for v in check['matches'])
        save(OUT/'protocol.json',plan)
        save(OUT/'preflight.json',check)
        save(OUT/'registration.json',cli.start(check,RUN,'analysis_only','复用真实白色收集与果色坐标，补单坐标、来源控制和原生写入测量。',white.RUN))
    assert read(OUT/'protocol.json')['analysis']['selection']==spec
    shutil.copyfile(white.OUT/'questions.jsonl',OUT/'questions.jsonl')
    status='completed'
    with (OUT/'runtime.log').open('a',encoding='utf-8') as stream:
        def log(line):
            print(line,file=stream,flush=True)
            print(line,flush=True)
        try:
            log('开始复用已核验的 24 个原场分片，仅 CPU。')
            with threadpool_limits(limits=3):
                arrays,down,rows=native(qs,log)
                analyse(qs,arrays,down,rows,split)
        except Exception as exc:
            import traceback
            log(traceback.format_exc())
            status='failed'
            save(OUT/'conclusion.json',dict(status=status,error=repr(exc)))
    files={'protocol.json':'protocol','questions.jsonl':'questions','conclusion.json':'results','runtime.log':'log',
           'preflight.json':'reproducibility','registration.json':'reproducibility','centre-search.json':'reproducibility',
           'writer-freeze.json':'reproducibility','case_results.jsonl':'case_results','source-pairs.jsonl':'case_results','writers-3d.html':'derived'}
    for p in paths:
        shutil.copyfile(p,OUT/p.name)
        files[p.name]='script' if p.suffix=='.py' else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items() if (OUT/n).exists()]))
    receipt=cli.submit(RUN,OUT/'archive-files.json',status,'保留白色来源对照、原生坐标和各单元写入及失败情况。')
    readback(center,OUT,RUN,receipt)
    print(status,receipt['receipt_sha256'],flush=True)
    if status!='completed':
        raise RuntimeError(read(OUT/'conclusion.json'))


if __name__=='__main__':
    main()
