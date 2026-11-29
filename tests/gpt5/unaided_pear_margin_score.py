"""First-step BF16 relative-score analysis and an audit confined to released material."""
import json
import math
from collections import defaultdict
import numpy as np
from unaided_pear_margin import ENTRY,OUT,WORK,OLD,COLORS,PARENT_ID,ROOT,read,save,lines,write_lines,file_sha,digest

def lse(values):
    v=np.asarray(values,dtype=np.float64)
    return float(np.logaddexp.reduce(v))

def measures(scores,state):
    brown=scores['brown'];other=[v for c,v in scores.items() if c!='brown']
    return dict(M=brown-scores[('green','yellow')[state]],S=brown-lse(other))

def released(file):
    prefixes=tuple('{"case_id":"'+k+'/' for k in ('calibration','discovery','control'))
    with (OLD/file).open(encoding='utf8') as stream:
        for line in stream:
            if line.startswith(prefixes):yield json.loads(line)

def screen(old):
    known={r['obj']:r for r in old if r['task']=='identity'}
    controls={(r['crop'],r['frame'],r['state']):r for r in old if r['task']=='crop-stage'}
    groups=defaultdict(list)
    for r in old:
        if r['task']=='paired':groups[r['obj']].append(r)
    accepted={'pepper':('pepper','bell pepper','chili pepper','chilli pepper','sweet pepper','chili','chilli','capsicum'),'eggplant':('eggplant','aubergine')}
    audit=[]
    for obj,rr in groups.items():
        rr=sorted(rr,key=lambda r:(r['frame'],r['state']));crop=rr[0]['crop'];ident=known[obj]
        assert len(rr)==4 and all(r['sample_stage'] in ('calibration','discovery') for r in rr)
        named=[];base=[];targets=[];gain=[]
        for r in rr:
            c=controls[crop,r['frame'],r['state']]
            named.append(r['output'] if r['eos'] else None);base.append(c['output'] if c['eos'] else None);targets.append(r['expected'])
        for f in range(2):
            idx=[f*2,f*2+1];gain.append(sum(int(named[i]==targets[i])-int(base[i]==targets[i]) for i in idx))
        recognized=bool(ident['eos'] and ident['output'] in accepted.get(crop,(crop,)))
        all_right=named==targets
        audit.append(dict(obj=obj,noun=rr[0]['noun'],crop=crop,source=rr[0]['source'],identity=ident['output'],recognized=recognized,
            all_right=all_right,both_gains=min(gain)>0,single_name_candidate=recognized and all_right and min(gain)>0,
            named=named,baseline=base,targets=targets,frame_gain=gain,case_ids=[ident['case_id']]+[r['case_id'] for r in rr]))
    return audit

def analyse():
    p=read(OUT/'protocol.json');sel=p['analysis']['selection'];registration=read(OUT/'registration.json')
    assert registration['decision']=='analysis_only' and registration['source_run_id']==sel['parent']
    assert digest(p)==read(OUT/'preflight.json')['plan_sha256']
    for n,h in sel['deps'].items():assert file_sha(ENTRY.with_name(n))==h
    assert file_sha(OUT/'frozen-comparisons.json')==sel['comparison'] and file_sha(OUT/'history.json')==sel['history']
    for key,folder in ((sel['parent'],WORK),(PARENT_ID,OLD)):
        for n,h in read(OUT/'history.json')['parents'][key]['files'].items():assert file_sha(folder/n)==h
    frozen=read(OUT/'frozen-comparisons.json');forms=frozen['forms']
    qs={q['case_id']:q for q in lines(OUT/'questions.jsonl')};answers={a['case_id']:a for a in lines(WORK/'native-answers.jsonl')}
    rec={};errors=[];argmax=0
    for n,h in read(WORK/'native.json')['files'].items():
        assert file_sha(WORK/n)==h
        with np.load(WORK/n,allow_pickle=False) as data:
            logits=(data['logits'].astype(np.uint32)<<16).view(np.float32)
            for j,cid in enumerate(data['ids'].tolist()):
                q=qs[cid];a=answers[cid];x=logits[j].astype(np.float64)
                assert np.isfinite(x).all() and x.argmax()==a['generated_ids'][0];argmax+=1
                row={k:q[k] for k in ('case_id','name','task','frame','state','target','parent')}|dict(output=a['output'],eos=a['eos'],prompt_token=q['input_ids'][-1],position=len(q['input_ids'])-1)
                if q['task'] not in ('colour','bridge'):
                    rec[cid]=row|dict(missing='辨认题未冻结颜色终点。');continue
                v={c:[float(x[z['id']]) for z in spellings] for c,spellings in forms.items()}
                scores={c:lse(v[c]) for c in COLORS};literal={c:v[c][0] for c in COLORS}
                assert all(len({t['id'] for t in forms[c]})==len(v[c]) for c in COLORS)
                sm=measures(scores,q['state']);lower=measures(literal,q['state'])
                prob=np.exp(x-lse(x));masses={c:sum(prob[t['id']] for t in forms[c]) for c in COLORS}
                winner=('green','yellow')[q['state']]
                err=max(abs(sm['M']-math.log(masses['brown']/masses[winner])),
                        abs(sm['S']-math.log(masses['brown']/sum(a for c,a in masses.items() if c!='brown'))))
                errors.append(err);assert err<1e-9
                brown=forms['brown'][0]['id']
                rec[cid]=row|dict(variants=v,scores=scores,**sm,literal=lower['M'],brown_mass=masses['brown'],
                    brown_rank=1+int((x>x[brown]).sum()),stage_winner=winner,old=False)
    assert set(rec)==set(qs) and argmax==len(qs)
    comparisons=[]
    for match in frozen['pairs']:
        r=rec[match['candidate']];b=rec[match['baseline']]
        assert r['frame']==b['frame'] and r['state']==b['state']
        delta={k:r[k]-b[k] for k in ('M','S','literal','brown_mass')}
        eos_check=r['eos'] and b['eos'] and r['output']==b['output']==match['stage_winner']
        comparisons.append(match|dict(delta=delta,aligned_winners=eos_check,passed=bool(eos_check and delta['M']>=.5 and delta['S']>0 and delta['literal']>0),
            candidate_length=len(qs[r['case_id']]['input_ids']),baseline_length=len(qs[b['case_id']]['input_ids'])))
    old=list(released('case_results.jsonl'))
    public=screen(old);write_lines(OUT/'public-screen.jsonl',public)
    oldq={q['case_id']:q for q in lines(WORK/'parent-cases.jsonl')}
    for r in old:
        cid=r['case_id']
        if cid not in oldq or r['task'] not in ('paired','crop-stage') or r['crop']!='pear':continue
        scores=dict(zip(COLORS,r['color_scores'],strict=True));q=oldq[cid]
        row=dict(case_id='old/'+cid,name=q['noun'],task=r['task'],frame=r['frame'],state=r['state'],target=r['expected'],eos=r['eos'],
                  output=r['output'],prompt_token=q['input_ids'][-1],position=len(q['input_ids'])-1,old=True,variants=None,scores=scores,**measures(scores,r['state']))
        rec[row['case_id']]=row
    assert sum(r.get('old',False) for r in rec.values())==12
    old_deltas=[]
    for common in ('Bartlett','Bosc'):
        for f in (0,1):
            for stage in (0,1):
                r=rec[f'old/calibration/CALPEAR:{common}/paired/{f}/{stage}'];c=rec[f'old/control/control:pear/crop-stage/{f}/{stage}']
                old_deltas.append(dict(common=common,frame=f,state=stage,delta_M=r['M']-c['M'],delta_S=r['S']-c['S']))
    bridge={r['name']:{k:r[k]-rec['old/'+r['parent']][k] for k in ('M','S')} for r in rec.values() if r['task']=='bridge'}
    passes={name:all(c['passed'] for c in comparisons if c['alias']==name) for name in ('apremont','calebasse')}
    save(OUT/'contrasts.json',dict(new=comparisons,old=old_deltas,common_bridge=bridge))
    write_lines(OUT/'case_results.jsonl',rec.values())
    save(OUT/'validation.json',dict(verified_native_argmax=argmax,errors_checked=len(errors),max_error=max(errors),old_score_rows=len(old_deltas)+4,readout='actual last input token',gpu_runs=0))
    save(OUT/'conclusion.json',dict(run=registration['id'],scores=len(errors),gates=passes,passed=all(passes.values()),
        cells_pass=sum(c['passed'] for c in comparisons),positive_M=sum(c['delta']['M']>0 for c in comparisons),
        N=len(public),identified=sum(z['recognized'] for z in public),all_right=sum(z['all_right'] for z in public),
        named_above_default_both=sum(z['all_right'] and z['both_gains'] for z in public),
        candidates=[z['obj'] for z in public if z['single_name_candidate']],interventions=0))
    print('Native CPU reanalysis complete',read(OUT/'conclusion.json'),flush=True)
