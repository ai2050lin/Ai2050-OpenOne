"""Attribute measured B38 red/white writes to native heads and SwiGLU units under matched aliases."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.special import expit
from scipy.stats import binomtest, rankdata
from threadpoolctl import threadpool_limits

import free_alias_b38_split as branch
import free_alias_b38_cpu_replay as replicate
from green_source_shape_technical import (CENTER,MDL,TOKEN_FILE,Center,Client,assert_closed,checked_dir,
    digest,file_sha,read,readback,save,snapshot,validate_plan,write_questions)
from white_source_shape_field_preflight import lines

HERE=branch.HERE
OUT=HERE/'result/free_b38_alias_writers_v1'
SCRIPT=HERE/'free_b38_alias_writers.py'
VIEW=HERE/'free_b38_alias_writers.html'
METHOD='free-b38-alias-writers.v1'
RUN='free-b38-alias-writers-v1'
SEED=3735003
RULE=dict(
    question='Which components write a red/white signal shared by two names of the same plant, and which track the difference between these names? Exactly reuse B38 pre-O weighted head outputs, G/U/A and all overlapping residual boundaries. Native zero-based ids. No GPU, interventions or fresh test families.',
    computation='For answer position and w=gamma*(unembed_red-unembed_white), take w@O_h times the weighted value output of each head, or (w@down_j)*A_j. Divide each term by the RMS denominator at the sublayer output. Measure the target from archived residuals w dot (after-before) / RMS(after). Record separately the rescaling of the input w dot before*(1/RMS(after)-1/RMS(before)) and BF16 residual discrepancy. Within each name pair define differential as common minus Latin, shared as their mean (retain arm signs; a positive mean alone does not imply both arms positive).',
    calibration='Preserve all 264 pair/layout identities and exact token outputs from parent, and compare computed RMS-normalized sublayer changes to archived margins per case at 1e-8 absolute. Sum all 40 heads and all 17408 units separately. Require relative root-squared residual <=.10 per split and sublayer on single arm and within-pair difference before evaluating predictor. Record cancellation, rounding and negative findings. Per MLP candidate independently reconstruct BF16 rounded SiLU(G) times U from archived G/U and require >=.9995 exact across native archived activations.',
    discovery='Use only original 16 discovery genera, both organs, both frames, primary layout. Separately rank by RMS of shared and differential direct write across 64 pairs. Ties break on ascending native index; fix top 4 heads or 8 MLP units for each quantity. Intersections explicitly allowed. This is a direct write ranking rather than coactivation or stored semantic label. Save IDs and matched control pools before reading held scores. Index case and repeated layouts withheld from selection.',
    matching='Discovery-only four empirical rank metrics per part: RMS native activation (abs A or head channel RMS); rate above the global median native magnitude for this sublayer; RMS norm of the true residual vector written by that head or unit; and red/white output leverage (norm of w@O_h or abs(w@down_j)). Exclude the union of selected units of that same component class. A control must be within .20 quantile for heads or .08 for units in each metric; per candidate use up to 32 closest by maximum discrepancy, native ID to break ties. Choose up to 64 distinct sorted groups, no duplicates within group, 2048 seeded proposals; require >=8 groups to evaluate specificity. Preserve exact availability if no matched controls; independent descriptive reconstruction can still be assessed.',
    gate='Primary: predict the measured total direct write of each sublayer on 44 other open genera, independently for each organ/frame. For the shared and differential targets use the corresponding selected component sum plus median discovery residual in that cell. Compare against the median discovery total (constant), and against median per-genus absolute error of matched equal-budget sums each with its own discovery residual calibration. Against each require >=10% lower mean absolute error and one-sided paired sign p*32<=.05 (four panels, two roles, two parts, two comparators). Report baseline and matched gates individually, require both in every panel for transferable specificity. Repeat-layout and index case are descriptive. Also report wrong-role groups on same targets descriptively. No coloring a component causal on this test.',
    gate_value='For the union of fitted MLP units split the differential write via the symmetric product identities into gate-change, up-change, RMS scale-change and actual BF16 product-rounding remainder. Compare their signed magnitudes, do not allocate a fixed memory fraction. Exposed index examples may additionally list locally largest writers labelled descriptive only.',
    behavior='Preserve original actual aligned first token and all nonred/white or unchanged words; source parent had too few literal red/white flips for intervention. No assertions of transfer to copying, shape, truly blind genera or independent node.')


def register():
    client=Client(CENTER,token_file=TOKEN_FILE);ctr=Center(CENTER,TOKEN_FILE);assert_closed(ctr)
    loc=read(branch.OUT/'run-location.json');src=Path(read(Path(loc['record'])/'review.json')['scratch'])
    parent=client.request('/runs/'+loc['run_id']+'/receipt?verify=true')
    assert parent['readback_verified'] and parent['receipt_sha256']==read(branch.OUT/'readback.json')['receipt_sha256']
    copy=branch.old.base.parent(client,replicate.OUT,['conclusion.json','case_results.jsonl','questions.jsonl'])
    files={r['name']:r['sha256'] for r in parent['artifacts']}
    used=['pilot-native.npz','cohort-native.npz','case_results.jsonl','technical.json','protocol.json','questions.jsonl']
    assert all(file_sha(src/n)==files[n] for n in used)
    plan=read(src/'protocol.json')
    assert snapshot(MDL)==plan['acquisition']['model_snapshot'] and file_sha(MDL/'tokenizer.json')==plan['acquisition']['tokenizer_sha256']
    scope=dict(rule=RULE,seed=SEED,parents=[parent['receipt_sha256'],copy['receipt']],files={n:files[n] for n in used},
               dependencies={p.name:file_sha(p) for p in [SCRIPT,VIEW,Path(branch.old.base.organ.__file__),Path(branch.old.base.__file__)]})
    plan.update(title='B38 的红白写入来自哪些头和单元：分开同物两名称的平均与差值',
        objective=RULE['question'],principle=RULE['computation'],criteria=RULE['gate']+' '+RULE['calibration'],
        hypothesis='Small native B38 groups reproduce a held same-species alias effect beyond a discovery prior and amplitude-matched alternatives.',
        alternatives='High write dose, common shift, broad colour lexical axis or rounding effects can mimic a selective recall component.',
        analysis=dict(method_version=METHOD,selection=scope,code_sha256=digest(scope['dependencies']),scoring_sha256=digest(RULE),
                      required_artifact_roles=['questions','case_results','results','script','log','protocol','reproducibility']))
    validate_plan(plan)
    if not (OUT/'registration.json').exists():
        assert read(OUT/'centre-search.json')[METHOD]['total']==0 and not client.request('/runs?method='+METHOD+'&limit=1')['total']
        pf=client.preflight(plan);assert any(v['run_id']==loc['run_id'] and 'same_acquisition_key' in v['reasons'] for v in pf['matches'])
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',pf)
        save(OUT/'registration.json',client.start(pf,RUN,'analysis_only','在原场上定位候选头及单元，按真实写入剂量匹配并检验跨属重建。',loc['run_id']))
    assert digest(read(OUT/'protocol.json'))==digest(plan)
    return src


def choose_controls(metrics, groups, kind):
    ranks=np.stack([rankdata(v)/len(v) for v in metrics],axis=1)
    excluded=set(groups['shared'])|set(groups['difference'])
    rng=np.random.default_rng(SEED+int(kind=='mlp'))
    out={}
    for role,units in groups.items():
        candidates=[];counts=[]
        for unit in units:
            dist=np.max(abs(ranks-ranks[unit]),axis=1)
            eligible=sorted((int(k) for k in np.flatnonzero(dist<=(.08 if kind=='mlp' else .20)) if k not in excluded),key=lambda k:(dist[k],k))
            counts.append(len(eligible));candidates.append(eligible[:32])
        matched=set()
        if all(candidates):
            for _ in range(2048):
                chosen=set()
                for i in sorted(range(len(units)),key=lambda j:(len(candidates[j]),j)):
                    possible=[v for v in candidates[i] if v not in chosen]
                    if not possible:break
                    chosen.add(possible[int(rng.integers(len(possible)))])
                if len(chosen)==len(units):matched.add(tuple(sorted(chosen)))
                if len(matched)==64:break
        out[role]=dict(counts=counts,pools=candidates,groups=sorted(matched))
    return out


def get_arrays(path,ids_for_split):
    with np.load(path,allow_pickle=False) as z:
        all_ids=z['ids'].tolist()
        pick=[i for i,c in enumerate(all_ids) if c in ids_for_split]
        unpack=branch.old.base.organ.unpack
        data={k:unpack(z[k][pick]) for k in ('heads','a','g','u')}
        data['field']=unpack(z['fields'][pick,:,1])
        data['ids']=[all_ids[i] for i in pick]
        data['shifts']=z['shift'][pick].tolist()
    return data


def outputs(data,w,proj,eps):
    h=data['field'];den=np.sqrt(np.mean(h*h,axis=-1)+eps)
    raw=h@w
    out={}
    for part,j,k,key in [('head',1,2,'heads'),('mlp',2,3,'a')]:
        x=data[key]
        v=x*proj[part]/den[:,k,None]
        if part=='head':v=v.reshape(len(x),40,128).sum(-1)
        target=(raw[:,k]-raw[:,j])/den[:,k]
        norm=raw[:,j]*(1/den[:,k]-1/den[:,j])
        out[part]=dict(values=v,target=target,norm=norm,error=target-v.sum(1),inv=1/den[:,k],lens=raw[:,k]/den[:,k]-raw[:,j]/den[:,j])
    return out


def pair_indices(data,pairs):
    ix={(c,s):i for i,(c,s) in enumerate(zip(data['ids'],data['shifts']))}
    return np.array([[ix[c,r['shift']] for c in r['ids']] for r in pairs])


def compose(value,idx,role):
    arms=value[idx]
    return arms[:,1]-arms[:,0] if role=='difference' else arms.mean(axis=1)


def select(data,rows,out,wo,down,projs):
    idx=pair_indices(data,[r for r in rows if r['shift']==0])
    use=idx.ravel();assert len(idx)==64 and len(set(use))==128
    frozen={}
    for part,budget in [('head',4),('mlp',8)]:
        groups={}
        for role in ('shared','difference'):
            arr=compose(out[part]['values'],idx,role)
            power=np.mean(arr**2,axis=0)
            groups[role]=np.argsort(-power,kind='stable')[:budget].tolist()
        if part=='mlp':
            mag=abs(data['a'][use])
            dose=np.sqrt((mag**2).mean(0))*np.linalg.norm(down,axis=0)
            leverage=abs(projs[part])
        else:
            vec=data['heads'][use].reshape(-1,40,128)
            mag=np.sqrt(np.mean(vec**2,axis=2));dose=np.zeros(40)
            for j in range(40):
                residual=vec[:,j]@wo[:,128*j:128*(j+1)].T
                dose[j]=np.sqrt(np.mean(np.sum(residual*residual,axis=1)))
            leverage=np.linalg.norm(projs[part].reshape(40,128),axis=1)
        med=float(np.median(mag))
        metrics=[np.sqrt(np.mean(mag**2,0)),np.mean(mag>=med,axis=0),dose,leverage]
        frozen[part]=dict(groups=groups,controls=choose_controls(metrics,groups,part),activation_threshold=med)
    return frozen


def signed(raw,group,role):
    return [float(x) for x in raw[group]] if role is None else float(raw[group].sum())


def summarize(data,rows,out,frozen,projs):
    idx=pair_indices(data,rows)
    si=branch.old.base.round_bf16(data['g']*expit(data['g']))
    product_exact=float(np.mean(branch.old.base.round_bf16(si*data['u'])==data['a']))
    calibrations={};control_values={};records=[]
    for part in ('head','mlp'):
        m=out[part];i,j=(1,2) if part=='head' else (2,3)
        expected=np.array([[v[j]-v[i] for v in r['values']] for r in rows])
        assert np.max(abs(expected-m['lens'][idx]))<1e-8
        def relative(error,target):
            return float(np.linalg.norm(error)/np.linalg.norm(target)) if np.any(target) else None
        e=m['error'][idx];t=m['target'][idx]
        calibrations[part]=dict(arm_relative=relative(e,t),diff_relative=relative(e[:,1]-e[:,0],t[:,1]-t[:,0]))
        control_values[part]={}
        for role in ('difference','shared'):
            ctrl=frozen[part]['controls'][role]['groups'];v=compose(m['values'],idx,role)
            control_values[part][role]=v[:,np.asarray(ctrl)].sum(-1) if ctrl else np.empty((len(rows),0))
    for ii,(r,(l,c)) in enumerate(zip(rows,idx)):
        rec={k:r[k] for k in ('genus','names','part','frame','split','shift','ids','prompts','measured_first','archived_answers','archived_first','documented','source')}
        rec['parts']={}
        for part in ('head','mlp'):
            m=out[part];f=frozen[part];units=sorted(set(sum(f['groups'].values(),[])))
            p=m['values'];diff=p[c]-p[l];avg=(p[c]+p[l])/2
            info=dict(ids=units,arms=p[[l,c]][:,units].tolist(),difference=diff[units].tolist(),shared=avg[units].tolist(),
                      direct=m['target'][[l,c]].tolist(),normalization=m['norm'][[l,c]].tolist(),rounding=m['error'][[l,c]].tolist())
            info['readouts']={}
            for role,arr in [('shared',avg),('difference',diff)]:
                own=f['groups'][role];other=f['groups']['difference' if role=='shared' else 'shared']
                info['readouts'][role]=dict(target=float(np.mean(info['direct']) if role=='shared' else np.diff(info['direct'])[0]),
                    own=signed(arr,own,role),other=signed(arr,other,role),controls=control_values[part][role][ii].tolist())
                if r['split']=='index':
                    top=np.argsort(-abs(arr),kind='stable')[:8]
                    info['readouts'][role]['local_largest']=[[int(j),float(arr[j])] for j in top]
            if part=='mlp':
                us=np.array(units);vl=data['u'][l,us];vc=data['u'][c,us];sl=si[l,us];sc=si[c,us]
                al=data['a'][l,us];ac=data['a'][c,us];il=m['inv'][l];ic=m['inv'][c];beta=projs['mlp'][us]
                coeff=beta*(ic+il)/2
                gu=(sc-sl)*(vc+vl)/2;up=(vc-vl)*(sc+sl)/2
                terms=np.array([coeff*gu,coeff*up,beta*(ac+al)*(ic-il)/2,coeff*(ac-al-gu-up)])
                np.testing.assert_allclose(terms.sum(0),diff[us],atol=1e-10)
                info['gate_up_scale_round']=terms.tolist()
            rec['parts'][part]=info
        records.append(rec)
    return records,dict(parts=calibrations,bf16_product_exact=product_exact)


def test_error(base,model):
    d=base-model;n=int(sum(d!=0));wins=int(sum(d>0))
    reduction=float(1-model.mean()/base.mean()) if base.mean()>0 else None
    p=float(min(1.,32*binomtest(wins,n,.5,alternative='greater').pvalue)) if n else 1.
    return dict(n=n,wins=wins,reduction=reduction,adjusted_p=p,passed=bool(reduction is not None and reduction>=.10 and p<=.05))


def assess(records):
    output={}
    for task in ('flower/0','flower/1','fruit/0','fruit/1'):
        part,frame=task.split('/');frame=int(frame)
        fit=[r for r in records if (r['part'],r['frame'],r['split'],r['shift'])==(part,frame,'discovery',0)]
        held=[r for r in records if (r['part'],r['frame'],r['split'],r['shift'])==(part,frame,'new',0)]
        assert (len(fit),len(held))==(16,44)
        panel={}
        for component in ('head','mlp'):
            for role in ('shared','difference'):
                def readouts(rs,k):
                    return np.array([r['parts'][component]['readouts'][role][k] for r in rs])
                y=readouts(held,'target');train_y=readouts(fit,'target')
                errors={}
                for group in ('own','other'):
                    intercept=float(np.median(train_y-readouts(fit,group)))
                    err=abs(y-readouts(held,group)-intercept);errors[group]=err
                zero=abs(y-np.median(train_y))
                ctl=readouts(held,'controls');nc=ctl.shape[1];candidate=errors['own']
                r=dict(held=len(y),controls=nc,mae=float(candidate.mean()),constant_mae=float(zero.mean()),
                       wrong_role_mae=float(errors['other'].mean()),constant_test=test_error(zero,candidate),control_test=None)
                if nc>=8:
                    biases=np.median(train_y[:,None]-readouts(fit,'controls'),axis=0)
                    matched=np.median(abs(y[:,None]-ctl-biases),axis=1)
                    r['matched_mae']=float(matched.mean());r['control_test']=test_error(matched,candidate)
                r['passed']=bool(r['constant_test']['passed'] and r['control_test'] and r['control_test']['passed'])
                panel[f'{component}-{role}']=r
        output[task]=panel
    return output


def calculate(src):
    allpairs=lines(src/'case_results.jsonl');assert len(allpairs)==264
    weights=branch.old.base.organ.matrix
    w=weights('lm_head.weight',[1151,5782])*weights('model.norm.weight');w=w[0]-w[1]
    wo=weights('model.layers.38.self_attn.o_proj.weight');down=weights('model.layers.38.mlp.down_proj.weight')
    assert wo.shape==(5120,5120) and down.shape==(5120,17408)
    projs={'head':w@wo,'mlp':w@down}
    np.savez_compressed(OUT/'red-white-coefficients.npz',head=projs['head'].reshape(40,128),mlp=projs['mlp'])
    eps=read(MDL/'config.json')['rms_norm_eps'];records=[];tech={}
    for split,stage in [('discovery','cohort'),('new','cohort'),('index','pilot')]:
        rows=[r for r in allpairs if r['split']==split]
        ids={c for r in rows for c in r['ids']};data=get_arrays(src/(stage+'-native.npz'),ids);out=outputs(data,w,projs,eps)
        if split=='discovery':
            frozen=select(data,rows,out,wo,down,projs)
            save(OUT/'frozen-groups.json',frozen)
            del wo,down
        converted,checks=summarize(data,rows,out,frozen,projs)
        records.extend(converted);tech[split]=checks
        del data,out
    passed=all(v['bf16_product_exact']>=.9995 and all(0<=y<=.10 for part in v['parts'].values() for y in part.values()) for v in tech.values())
    report=dict(technical=tech,technical_passed=passed,gpu_seconds=0,question_pairs=len(records),
            group_freeze_sha256=file_sha(OUT/'frozen-groups.json'),panels=assess(records) if passed else None,
            limitation='Canonical red versus white output direction, native linear write logit lens. No further independent node, attention source, typicality or causal test.')
    save(OUT/'conclusion.json',report);write_questions(OUT/'case_results.jsonl',records)
    shutil.copyfile(src/'questions.jsonl',OUT/'questions.jsonl')
    lib=HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    template=VIEW.read_text(encoding='utf8').replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    compact=[{k:v for k,v in r.items() if k!='parts'}|{'parts':{s:{k:v for k,v in d.items() if k!='readouts'} for s,d in r['parts'].items()}} for r in records]
    (OUT/'writers-3d.html').write_text(template.replace('__DATA__',json.dumps(dict(rows=compact,groups={k:v['groups'] for k,v in frozen.items()}),ensure_ascii=False).replace('</','<\\/')),encoding='utf8')
    (OUT/'runtime.log').write_text('Discovery-only selection; frozen groups written before held and index rows were scored. CPU only. '+str(passed)+' technical gate.\n',encoding='utf8')


def main(action):
    checked_dir(OUT,180*2**20,operation='B38原生写入成分复算')
    src=register()
    if action=='compute':
        with threadpool_limits(limits=4):calculate(src)
        return
    assert action=='archive' and not read(OUT/'browser-check.json')['errors']
    files={'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','protocol.json':'protocol','runtime.log':'log',
           'frozen-groups.json':'reproducibility','red-white-coefficients.npz':'reproducibility','centre-search.json':'reproducibility','preflight.json':'reproducibility',
           'registration.json':'reproducibility','writers-3d.html':'derived','browser-check.json':'reproducibility'}
    for p in (SCRIPT,VIEW):
        shutil.copyfile(p,OUT/p.name);files[p.name]='script' if p==SCRIPT else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in files.items()]))
    c=Client(CENTER,token_file=TOKEN_FILE);receipt=c.submit(RUN,OUT/'archive-files.json','completed','冻结候选与跨属写入复算、候选匹配缺口、真实换词及同题原值3D。')
    readback(Center(CENTER,TOKEN_FILE),OUT,RUN,receipt);print('Verified',len(receipt['artifacts']))


if __name__=='__main__':main(sys.argv[1])
