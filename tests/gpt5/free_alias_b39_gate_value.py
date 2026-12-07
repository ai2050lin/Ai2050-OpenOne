"""Resolve the gate and value terms in the final MLP write when only a plant name changes."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.special import expit
from scipy.stats import binomtest, rankdata
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer

import plant_organ_colour_communities as organ
import free_organ_same_answer_validity as prior
from green_source_shape_technical import (CENTER, MDL, TOKEN_FILE, Center, Client, assert_closed,
    checked_dir, digest, file_sha, read, readback, save, snapshot, validate_plan, write_questions)
from white_source_shape_field_preflight import lines


OUT = prior.HERE/'result/free_alias_b39_gate_value_v1'
METHOD = 'free-alias-b39-gate-value.v1'
RUN = 'free-alias-b39-gate-value-v1'
RULE = dict(
    contrast='Open 44 genera only. Within species, organ and frame, common minus scientific name at the pre-answer token. Both prompts must have no palette in the text or display name and no flagged name cue. Record every exclusion, both actual answers, and reference membership. Analyze all eleven canonical lowercase English tokens, centered across eleven. No answer-conditional sample selection.',
    measurement='In unnormalized residual coordinates project via final RMSNorm gamma times the unembedding rows. For a single question the omitted common positive RMS scalar preserves rankings. The between-name difference is a linear write diagnostic in these raw units, not the change of native logits. Decompose the change of SiLU(G)*U symmetrically: change of rounded SiLU times mean U, and mean rounded SiLU times change of U. Keep product-rounding residual separately. Report actual free answers independently of the eleven-token rankings.',
    control='Use exactly the previously registered per-colour B39 two-unit groups. Select 32 paired control groups per colour, discovery only, within .08 empirical quantile on four unit metrics (RMS native A, frequency abs(A)>=.05, down-column norm, absolute centered colour-axis projection). Exclude all candidate units; no replacement within a control group. Report insufficient matched controls. Fix RNG seed 3732001. Reuse a control unit in distinct draws only.',
    technical='Confirm exact tokenization and hashes, disjoint cohorts, distinct row IDs, prompt pair differs only in the displayed name. Reconstruct each rounded native product from archived G/U, >=99.95 percent BF16 exact. Relative Frobenius discrepancy of all-unit native direct-write delta versus actual delta(y-post) <=.10 pooled within each cohort. Keep arithmetic discrepancies and signed missing terms. On technical failure stop inference.',
    scoring='For each held organ/frame separately require >=12 clean disjoint genera. Predict the full B39 write change by the frozen pair per colour. Per genus average absolute error over eleven. Compare with zero predicted change and 32 matched controls (median per-genus MAE). Against each require >=10 percent lower mean MAE and one-sided paired exact sign p times 8 <=.05, in all four panels. Norms of full gate/value contributions and cancellation are descriptive; do not interpret them as fractions of memory. Free first-word changes and restricted winners are descriptive. Do not intervene on old answers or release sealed material.')


def parent(cli, folder, names):
    local = read(folder/'server-receipt.json')
    live = cli.request('/runs/'+local['run_id']+'/receipt?verify=true')
    assert live['readback_verified'] and local['receipt_sha256'] == live['receipt_sha256']
    files = {r['name']: r['sha256'] for r in live['artifacts']}
    assert all(file_sha(folder/n) == files[n] for n in names)
    return dict(run=local['run_id'], receipt=live['receipt_sha256'], files={n: files[n] for n in names})


def freeze(cli):
    deps = [Path(__file__), Path(organ.__file__), prior.HERE/'free_alias_gate_replay.html']
    p = parent(cli, organ.SRC, ['questions.jsonl','case_results.jsonl','discovery-B39.npz','held-B39.npz','protocol.json'])
    groups = parent(cli, organ.OUT, ['groups.json'])
    parsed = parent(cli, prior.OUT, ['questions.jsonl'])
    plan = read(organ.SRC/'protocol.json')
    assert snapshot(MDL) == plan['acquisition']['model_snapshot']
    assert file_sha(MDL/'tokenizer.json') == plan['acquisition']['tokenizer_sha256']
    tok = Tokenizer.from_file(str(MDL/'tokenizer.json'))
    ids = [tok.encode(w, add_special_tokens=False).ids for w in prior.COLORS]
    choices = plan['analysis']['selection']['choices']
    assert all(len(x)==1 and x[0] in g for x,g in zip(ids,choices,strict=True))
    spec = dict(rule=RULE, parents=[p,groups,parsed], colors=prior.COLORS, ids=[v[0] for v in ids],
                deps={f.name:file_sha(f) for f in deps})
    plan.update(title='同株换名时 B39 门控和值投影各写入多少颜色信号', objective=RULE['contrast'],
                hypothesis='The previously selected two units per hue account for a reproducible share of the name-dependent MLP write.',
                alternatives='Distributed changes, cancellation, lexical-name cues or an upstream shift.',
                principle=RULE['measurement'], criteria=RULE['scoring'], analysis=dict(method_version=METHOD,
                code_sha256=digest(spec['deps']), selection=spec, scoring_sha256=digest(RULE),
                required_artifact_roles=['protocol','questions','case_results','results','log','script','reproducibility']))
    validate_plan(plan)
    if not (OUT/'registration.json').exists():
        assert read(OUT/'centre-search.json')[METHOD]['total']==0 and not cli.request('/runs?method='+METHOD+'&limit=1')['total']
        pf = cli.preflight(plan)
        assert any(m['run_id']==p['run'] and 'same_acquisition_key' in m['reasons'] for m in pf['matches'])
        save(OUT/'protocol.json',plan)
        save(OUT/'preflight.json',pf)
        save(OUT/'registration.json',cli.start(pf,RUN,'analysis_only','复用真实原场，将同物换名后末层颜色写入分解为门变化、值变化及舍入项，核对原候选和匹配单元。',p['run']))
    assert digest(read(OUT/'protocol.json')) == digest(plan)
    return spec


def round_bf16(x):
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7fff + ((bits>>16)&1)) & np.uint32(0xffff0000)).view(np.float32).astype(np.float64)


def matches(acts, down, proj, groups):
    rng = np.random.default_rng(3732001)
    taken = set(groups.ravel())
    common = [np.sqrt(np.mean(acts**2,axis=0)),np.mean(abs(acts)>=.05,axis=0),np.linalg.norm(down,axis=0)]
    result = np.zeros((32,11,2),dtype=int)
    inventory = []
    for c, pair in enumerate(groups):
        ranks = np.stack([rankdata(v)/len(v) for v in common+[abs(proj[c])]],axis=1)
        pools = []
        for u in pair:
            pool = [int(v) for v in np.flatnonzero(np.max(abs(ranks-ranks[u]),axis=1)<=.08) if v not in taken]
            pools.append(pool)
        inventory.append([len(pool) for pool in pools])
        permitted = len(pools[0])*len(pools[1])-len(set(pools[0]) & set(pools[1]))
        if permitted<32:
            result[:,c] = -1
        else:
            drawn = set()
            while len(drawn)<32:
                a = pools[0][int(rng.integers(len(pools[0])))]
                b = pools[1][int(rng.integers(len(pools[1])))]
                if a!=b and (a,b) not in drawn:
                    result[len(drawn),c] = (a,b)
                    drawn.add((a,b))
    return result, inventory


def positive_test(base, candidate):
    wins = int(np.count_nonzero(base>candidate))
    n = int(np.count_nonzero(base!=candidate))
    gain = float(1-candidate.mean()/base.mean()) if base.mean()>0 else None
    p = min(1.,8*binomtest(wins,n,.5,alternative='greater').pvalue) if n else 1.
    return dict(wins=wins,non_ties=n,relative_error_reduction=gain,adjusted_p=p,passed=bool(gain is not None and gain>=.10 and p<=.05))


def compute(spec):
    all_q = {r['case_id']:r for r in lines(prior.OUT/'questions.jsonl') if r['cohort'] in ('discovery','held')}
    bank = {(q['cohort'],q['genus'],q['part'],q['frame'],q['mode']):q for q in all_q.values()}
    assert len(bank)==len(all_q)==352
    assert len({q['genus'] for q in all_q.values()})==44
    axis = organ.matrix('lm_head.weight',spec['ids'])*organ.matrix('model.norm.weight')
    axis -= axis.mean(0)
    down = organ.matrix('model.layers.39.mlp.down_proj.weight')
    proj = axis@down
    old = read(organ.OUT/'groups.json')
    groups = np.asarray(old['communities'])
    assert tuple(old['colours'])==prior.COLORS and groups.shape==(11,2)
    colors = np.arange(11)[:,None]
    rows, cases, missing, technical = [],[],[],{}
    for stage in ('discovery','held'):
        with np.load(organ.SRC/(stage+'-B39.npz'),allow_pickle=False) as z:
            ids = z['ids'].tolist()
            selected = [i for i,k in enumerate(ids) if k in all_q]
            assert len(set(ids))==len(ids) and len(selected)==176
            ix = {ids[i]:j for j,i in enumerate(selected)}
            g,u,a,post,y = [organ.unpack(z[k][selected]) for k in ('g','u','a','post','y')]
        s = round_bf16(g*expit(g))
        product = round_bf16(s*u)
        exact = float(np.mean(product==a))
        if stage=='discovery':
            fit = [ix[q['case_id']] for q in all_q.values() if q['cohort']==stage and not (q['explicit_hues'] or q['hints'])]
            control,pools = matches(a[fit],down,proj,groups)
            save(OUT/'controls.json',dict(groups=groups.tolist(),controls=control.tolist(),pool_sizes=pools,fit_cases=len(fit)))
        sum_sq = [0.,0.]
        for key,q in sorted(bank.items()):
            if key[0]!=stage or key[4]!='common': continue
            latin = bank[(*key[:4],'latin')]
            pair = [latin,q]
            assert q['refs']==latin['refs']
            def masked(r):
                marker='\nPlant: '+r['display']+'.'
                assert r['actual_input'].count(marker)==1
                return r['actual_input'].replace(marker,'\nPlant: <name>.')
            assert masked(q)==masked(latin)
            identity = dict(genus=q['genus'],taxon=q['noun'],cohort=stage,part=q['part'],frame=q['frame'],
                            ids=[r['case_id'] for r in pair],names=[r['display'] for r in pair],refs=q['refs'])
            cases.append(identity|dict(prompts=[r['actual_input'] for r in pair],tokens=[r['input_ids'] for r in pair]))
            flags = [sorted(set(r['explicit_hues']+r['hints'])) for r in pair]
            if any(flags):
                missing.append(identity|dict(excluded=flags));continue
            l,h = [ix[r['case_id']] for r in pair]
            da = a[h]-a[l]
            gate = (s[h]-s[l])*(u[h]+u[l])*.5
            val = (u[h]-u[l])*(s[h]+s[l])*.5
            native = proj@da
            target = axis@((y[h]-post[h])-(y[l]-post[l]))
            sum_sq[0]+=float(np.sum((target-native)**2));sum_sq[1]+=float(target@target)
            local = lambda arr: np.sum(proj[colors,groups]*arr[groups],axis=1)
            group = local(da)
            ctrl_error = None
            if np.min(control)>=0:
                cw = (proj[colors,control]*da[control]).sum(axis=2)
                ctrl_error = float(np.median(abs(cw-target).mean(axis=1)))
            rg,rv = proj@gate,proj@val
            base = axis@(post[h]+y[l]-post[l])
            row = identity|dict(answers=[r['answer'] for r in pair],first=[r['first'] for r in pair],
                    listed=[r['listed'] for r in pair],valid=[r['valid'] for r in pair],
                    full=target.tolist(),native=native.tolist(),gate=rg.tolist(),value=rv.tolist(),
                    rounding=(native-rg-rv).tolist(),group=group.tolist(),group_gate=local(gate).tolist(),group_value=local(val).tolist(),
                    unit_values=[dict(g=g[i,groups].tolist(),u=u[i,groups].tolist(),a=a[i,groups].tolist()) for i in (l,h)],
                    err_zero=float(abs(target).mean()),err_group=float(abs(target-group).mean()),err_control=ctrl_error,
                    canonical=[prior.COLORS[int(np.argmax(axis@y[i]))] for i in (l,h)],
                    transferred_canonical=[prior.COLORS[int(np.argmax(v))] for v in (base,base+group)])
            rows.append(row)
        assert sum_sq[1]>0
        discrepancy=(sum_sq[0]/sum_sq[1])**.5
        technical[stage]=dict(bf16_product_exact=exact,projection_relative_rms=discrepancy,passed=exact>=.9995 and discrepancy<=.10)
    write_questions(OUT/'questions.jsonl',cases)
    write_questions(OUT/'case_results.jsonl',rows)
    write_questions(OUT/'exclusions.jsonl',missing)
    ok=all(t['passed'] for t in technical.values())
    panels={}
    for part in ('flower','fruit'):
        for frame in (0,1):
            panel=[r for r in rows if (r['cohort'],r['part'],r['frame'])==('held',part,frame)]
            can_test=ok and len(panel)>=12 and all(r['err_control'] is not None for r in panel)
            result=dict(genera=len(panel),passed=False,tested=can_test)
            for key in ('zero','group','control'):
                e=[r['err_'+key] for r in panel if r['err_'+key] is not None]
                result['mae_'+key]=float(np.mean(e)) if e else None
            if can_test:
                candidate=np.array([r['err_group'] for r in panel])
                for key in ('zero','control'):
                    result[key]=positive_test(np.array([r['err_'+key] for r in panel]),candidate)
                result['passed']=all(result[k]['passed'] for k in ('zero','control'))
            norm=lambda k: float(np.linalg.norm([r[k] for r in panel]))
            if panel:
                result.update(gate_norm=norm('gate'),value_norm=norm('value'),target_norm=norm('full'),
                    changed_free_word=sum(r['answers'][0].strip()!=r['answers'][1].strip() for r in panel),
                    changed_canonical=sum(r['canonical'][0]!=r['canonical'][1] for r in panel),
                    canonical_agrees_free=sum(c==w.strip().lower().replace('grey','gray') for r in panel for c,w in zip(r['canonical'],r['answers'])))
            panels[f'{part}/{frame}']=result
    summary=dict(technical=technical,panels=panels,all_passed=all(v['passed'] for v in panels.values()),
                 valid_pairs=len(rows),excluded_pairs=len(missing),matched_units=pools,colors=prior.COLORS,gpu_seconds=0,
                 limit='Conditional arithmetic on previously opened names, final-position B39 only. No independent node, shape, memory-isolation or causal test.')
    save(OUT/'conclusion.json',summary)
    for_render=dict(colors=prior.COLORS,groups=groups.tolist(),rows=rows,prompts={r['ids'][0]:r['prompts'] for r in cases})
    template=(prior.HERE/'free_alias_gate_replay.html').read_text(encoding='utf8')
    lib=prior.HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    (OUT/'replay-3d.html').write_text(template.replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8')).replace('__DATA__',json.dumps(for_render,ensure_ascii=False).replace('</','<\\/')),encoding='utf8')
    return summary


def main(action):
    checked_dir(OUT,128*2**20,operation='无选项换名门值解析')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if (OUT/'server-receipt.json').exists():
        readback(center,OUT,RUN,read(OUT/'server-receipt.json'));return
    spec=freeze(cli)
    if action=='freeze':return
    if action=='compute':
        with threadpool_limits(limits=4): summary=compute(spec)
        (OUT/'runtime.log').write_text(json.dumps(summary['technical'])+'\n'+str(summary['valid_pairs'])+' eligible pairs; CPU only.\n',encoding='utf8')
        return
    assert action=='archive' and read(OUT/'browser-check.json')['errors']==[]
    files={'questions.jsonl':'questions','case_results.jsonl':'case_results','protocol.json':'protocol','conclusion.json':'results',
           'preflight.json':'reproducibility','registration.json':'reproducibility','centre-search.json':'reproducibility','exclusions.jsonl':'reproducibility',
           'controls.json':'reproducibility','browser-check.json':'reproducibility','replay-3d.html':'derived','runtime.log':'log'}
    for f in (Path(__file__),Path(organ.__file__),prior.HERE/'free_alias_gate_replay.html'):
        shutil.copyfile(f,OUT/f.name);files[f.name]='script' if f.suffix=='.py' else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items()]))
    receipt=cli.submit(RUN,OUT/'archive-files.json','completed','同物换名的门与值原场、投影复算、匹配对照、所有反例和同题回放。')
    readback(center,OUT,RUN,receipt)
    print('Verified',len(receipt['artifacts']),flush=True)


if __name__=='__main__':
    main(sys.argv[1])
