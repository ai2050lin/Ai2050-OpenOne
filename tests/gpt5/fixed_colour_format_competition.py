"""Separate actual hue changes from punctuation changes in the archived fixed-layout object experiment."""
from collections import Counter,defaultdict
from itertools import chain
import json
from pathlib import Path
import shutil
import sys
import unicodedata
from urllib.parse import urlencode
from unittest.mock import patch
import re

import numpy as np
from scipy.stats import binomtest
from tokenizers import Tokenizer

import unaided_colour_batch_layout as prev
from unaided_colour_batch_layout import (HERE,REPO,FIXED,ATLAS,Center,Client,CENTER,TOKEN_FILE,
    assert_closed,checked_dir,parent_receipt,read,save,readback,file_sha,digest,validate_plan,write_questions,lines)
from green_source_shape_technical import MDL
from object_colour_matched_routes import OUT as MATCH
import object_colour_matched_routes as material

LAST=prev.OUT.parent/'unaided_colour_width_aba_v1'
OUT=prev.OUT.parent/'fixed_colour_format_competition_v1'
METHOD='fixed-colour-format-competition.v1'
RUN='fixed-colour-format-competition-v1'
SCRIPT=Path(__file__).resolve()
VIEW=SCRIPT.with_suffix('.html')
QA=HERE.parent/'gpt5_temp/check_fixed_colour_format.cjs'
GROUPS=('head','b36','b39','learned8','static8')
RULE=dict(
 question='In the exact fixed 12x64 unaided native object runs, which observed component edits change a correct actual first hue to a different basic hue, and which to punctuation? Does an equal-dose rotation produce the identical endpoint and does the effect recur for the same object in two wordings?',
 material='All archived CoDa Single rows with the exact two original option-free frames, unique object/frame identity, no overt colour words; classify by exact native first token membership in frozen 11 colour groups, otherwise Unicode punctuation-only after whitespace trim, otherwise other. Preserve exact text/ID and other or nonlexical response. Single-token observation, no completion claim. Keep native train separately, validation and test with recorded original interventions separately. No re-acquisition. Match the pre-existing 53 human broad pairs by the SAME case ID AND full input; retain unavailable arms or pair partners. Count strong/reference material separately, no new family or shape truth.',
 arms='Within this original fixed-layout run only: B26/H36 object-source rerouting, B36 frozen 8, B39 frozen 4. B39 learned8 and static8 exploratory benchmarks. Each arm compared to its OWN registered signed-permutation residual rotation (equal norm), and common original physical full-vocabulary restoration. Admission requires true restored flag, actual physical==native ID and all 11 pooled scores exactly identical; dose>=.01 and ctrl/edit ratio in [.90,1.10]. Train missing arms are never treated as unchanged. Do not claim random-neuron matching or width robustness for unmeasured rows.',
 endpoints='For each arm separately start from a human-reference-colour actual first token. Compare both edit and rotation transitions into wrong basic hue, punctuation-only, other, or still reference colour; maintain exact token changed vs actual semantic colour. For matched events require same exact native token under the other arm; tabulate edit-only, rotation-only, and both changed, and whether both hit the same exact token. Separately report final eleven-colour winner after formatting change and native/edit/control target-minus-same-native-strongest-other-group margins. These pooled scores do not measure a punctuation logit. On naturally wrong hue and naturally punctuation also describe target rescues with the same control condition. All denominators and missing cases retained.',
 gate='Previously opened material only. Flag a class-specific effect for a later independent test, separately for wrong-hue and punctuation for each of the three prespecified parts, only if each split has >=16 distinct objects with original reference-colour start and valid arms in BOTH frames, first-token losses in the intervention exceed those in rotation for both frames in both splits, and a two-sided family sign test on the sum of event(edit)-event(rotation) across the two frames passes Bonferroni 0.05/6 on the pooled disjoint families. List family-level ties and discordance; learned/static excluded from nomination. Original new-family, shape, behaviour and prediction gates remain. Never equate a change to punctuation with failed eventual recall.',
 output='Return every actual arm, restoration, eligibility, counterexample, per-unit native G/U/A from both MLP blocks, and missing head channels/sequence/tie mask. Native logits are only pooled eleven-colour scores and top IDs, full natural vocabulary not supplied for this collection. Compare pairwise same-category fixed-length old object pairs with different references, exact-prompt match; no grouping evidence if a pair cannot be aligned.')
RULE['prediction']=('Secondary retrospective cross-wording prediction in fixed geometry: fit on train objects in the OPPOSITE frame only. '
    'For every validation/test question exclude all training nouns sharing its first WordNet noun sense, literal name or any ordinary direct hypernym. '
    'Require a resolved non-instance single direct parent for both train and recipient. WordNet first sense is provisional. '
    'Predict actual first token colour vs punctuation on that two-class subset; separately predict actual eleven-way hue conditionally among colour starts. '
    'Freeze standardised ridge least-squares one-hot classifier with unpenalized intercept, unit ridge penalty, no tuning. Baseline uses noun token length and '
    'broad WordNet category only. Add fixed native answer-position B36 A, B39 A, or both; no tokens from the output, reference colour or class scores as predictors. '
    'Require >=16 distinct train objects and >=2 observed classes, mark out-of-training colours as errors, ties in class order. Report balanced/micro accuracy, '
    'per-colour counts, improvements and losses against baseline in both old splits and directions. These objects and candidates have previously been opened; '
    'formal independent prediction status remains unavailable. Fixed-layout head channels, activation-frequency-matched random MLP units, and same-object shape data are missing.')


def search():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    matches={}
    for key,term in [('method',METHOD),('q','物体本色'),('q','标点'),('q','等形状'),('q','原词选色'),('q','错色')]:
        res=cli.request('/runs?'+urlencode({key:term,'limit':100}))
        matches[term]=dict(total=res['total'],runs=[[r['id'],r['plan']['title']] for r in res['items']])
    location=read(LAST/'run-location.json')
    latest=Path(read(Path(location['record'])/'review.json')['scratch'])
    parents={dr.name:parent_receipt(cli,dr,names) for dr,names in [
        (latest,('conclusion.json','protocol.json')),
        (FIXED,('protocol.json','case_results.jsonl','questions.jsonl','conclusion.json','frozen-units.json',
                'training-attribution.npz','validation.npz','test.npz','test.py')),
        (ATLAS,('protocol.json','questions.jsonl')),
        (MATCH,('material-freeze.json','protocol.json','questions.jsonl'))]}
    assert all(v['status']=='current_center_verified' for v in parents.values())
    if not (OUT/'centre-search.json').exists():
        save(OUT/'centre-search.json',dict(matches=matches,parents=parents))
    print('Verified four private parent receipts and similar analyses.',flush=True)


def register():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    proof=read(OUT/'centre-search.json')
    assert not (OUT/'registration.json').exists() and proof['matches'][METHOD]['total']==0
    assert cli.request('/runs?method='+METHOD+'&limit=1')['total']==0
    tax=parent_receipt(cli,MATCH,('wordnet.zip','wordnet-license.txt'))
    plan=read(FIXED/'protocol.json');old=read(ATLAS/'protocol.json')
    assert plan['acquisition']['model_snapshot']==old['acquisition']['model_snapshot'] and file_sha(MDL/'tokenizer.json')==plan['acquisition']['tokenizer_sha256']
    aq={q['case_id']:q for q in lines(ATLAS/'questions.jsonl')}
    allq=lines(FIXED/'questions.jsonl')
    matched=read(MATCH/'material-freeze.json');items={r['key']:r for r in matched['items']}
    with patch.object(material,'SIB',MATCH):
        names,synsets=material.taxonomy()
    roster=[];excluded=[]
    for q in allq:
        original=aq[q['case_id']];f=q['frame'];noun=q['noun']
        assert original['input_ids']==q['input_ids'] and original['prompt']==q['prompt']==material.FRAMES[f].format(noun)
        assert q['source']=='CoDa' and q['group']=='Single'
        overt=set(re.findall('[a-z]+',q['prompt'].lower())) & set(material.COLORS+['grey','golden','silver','scarlet','crimson','violet'])
        if q['lexical'] or overt:
            excluded.append(dict(case_id=q['case_id'],words=sorted(overt),lexical=q['lexical']));continue
        senses=names.get(noun.lower().replace(' ','_'),[]);s=synsets.get(senses[0],{}) if senses else {}
        parents=s.get('parents',[]);strong=items.get('CoDa|'+q['id'])
        roster.append(q|dict(sense=senses[0] if senses else None,word_senses=len(senses),category=s.get('category'),
            parent=parents[0] if len(parents)==1 and not s.get('instance') else None,
            strong=strong is not None))
    assert len({r['case_id'] for r in roster})==len(roster)
    split={}
    for r in roster:
        assert split.setdefault(r['id'],r['split'])==r['split']
    pairs=[dict(keys=e,ids=[items[k]['ids'] for k in e],nouns=[items[k]['noun'] for k in e],
                expected=[items[k]['colour'] for k in e]) for e in matched['panels']['human_broad']['pairs']]
    mp={q['case_id']:q for q in lines(MATCH/'questions.jsonl')}
    assert all(mp[c]['prompt']==aq[c]['prompt'] and mp[c]['input_ids']==aq[c]['input_ids'] for p in pairs for c in chain.from_iterable(p['ids']))
    write_questions(OUT/'questions.jsonl',roster)
    save(OUT/'material.json',dict(excluded=excluded,pairs=pairs))
    spec=dict(rules=RULE,parents=proof['parents'],taxonomy=tax,units=old['analysis']['selection']['units'],
        colors=old['analysis']['selection']['colors'],choices=old['analysis']['selection']['choices'],
        questions=file_sha(OUT/'questions.jsonl'),material=file_sha(OUT/'material.json'),budget_gpu_seconds=0,
        code={p.name:file_sha(p) for p in (SCRIPT,VIEW,QA)})
    plan.update(title='固定批形下区分换色词与换标点的原生干预和跨物名预测',objective=RULE['question'],principle=RULE['endpoints'],
        hypothesis='Some frozen component edits selectively change which colour is said and others change whether the first token names a colour.',
        alternatives='A rotated equal-size write can change the same word, format competition can dominate, and lexical/category priors can carry the apparent prediction.',
        criteria=RULE['gate'],analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(RULE),code_sha256=digest(spec['code']),
        required_artifact_roles=['case_results','questions','results','log','protocol','native_field','script','reproducibility']))
    validate_plan(plan);pre=cli.preflight(plan);origin=proof['parents'][FIXED.name]['run_id']
    assert any(m['run_id']==origin and 'same_acquisition_key' in m['reasons'] for m in pre['matches'])
    save(OUT/'protocol.json',plan);save(OUT/'preflight.json',pre)
    reg=cli.start(pre,RUN,'analysis_only','保持父采集，通过不同首词终点与跨父类跨问法预测拆分格式和色词竞争。',origin)
    assert reg['plan_sha']==digest(plan);save(OUT/'registration.json',reg)
    print('Frozen',len(roster),'questions and',len(pairs),'previously selected pairs.',flush=True)


def observe(qs,spec):
    tok=Tokenizer.from_file(str(MDL/'tokenizer.json'));names=spec['colors']
    hue={t:c for c,ids in zip(names,spec['choices']) for t in ids}
    source={r['case_id']:r for r in lines(FIXED/'case_results.jsonl')}
    arms=read(FIXED/'conclusion.json')['arms']
    field={}
    for name in ('training-attribution','validation','test'):
        with np.load(FIXED/(name+'.npz'),allow_pickle=False) as z:
            a,b=z['gua36'],z['gua39']
            for i,c in enumerate(z['ids'].tolist()):
                assert c not in field
                field[c]=dict(gua36=a[i].tolist(),gua39=b[i].tolist())
    def endpoint(token,ref):
        s=tok.decode([token],skip_special_tokens=False);p=s.strip()
        family=('reference' if hue[token]==ref else 'other_hue') if token in hue else (
            'punctuation' if p and all(unicodedata.category(c).startswith('P') for c in p) else 'other')
        return dict(id=token,word=s,kind=family,hue=hue.get(token))
    cases=[]
    for q in qs:
        r=source[q['case_id']];assert r['input']==q['prompt'] and r['expected']==q['expected']
        ref=q['expected'];ci=names.index(ref)
        labels=['native'] if q['split']=='train' else arms
        assert len(labels)==len(r['top'])==len(r['scores'])
        outputs={}
        native_scores=r['scores'][0];rival=max([j for j in range(len(names)) if j!=ci],key=lambda j:native_scores[j])
        for arm,token,scores in zip(labels,r['top'],r['scores']):
            outputs[arm]=endpoint(token,ref)|dict(scores=scores,margin=scores[ci]-scores[rival],
                hue_winners=[c for c,score in zip(names,scores) if score==max(scores)])
        base=outputs['native'];assert base['word']==r['output']
        data={k:q[k] for k in ('case_id','family_id','noun','frame','split','parent','sense','word_senses','category','strong','expected')}
        tests={}
        for g in GROUPS:
            if g not in outputs:continue
            edit,ctrl=outputs[g],outputs[g+'_ctrl'];de,dc=r['doses'][g]
            physical=outputs['physical']
            restored=(r['restored'] is True and physical==base)
            ok=restored and de>=.01 and .9<=dc/de<=1.1
            tests[g]=dict(eligible=ok,restored=restored,dose=[de,dc],ratio=dc/de if de else None,
                edit_preserves_id=edit['id']==base['id'],control_preserves_id=ctrl['id']==base['id'],
                edit_equals_control=edit['id']==ctrl['id'],ctrl_minus_edit_margin=ctrl['margin']-edit['margin'])
        cases.append(data|dict(n_tokens=len(q['span']),rival=names[rival],outputs=outputs,tests=tests,
            missing=[] if tests else ['training collection contains native arm only']))
    return cases,field


def summarize_arm(rows,g):
    valid=[r for r in rows if r['tests'].get(g,{}).get('eligible')]
    starts=[r for r in valid if r['outputs']['native']['kind']=='reference']
    table=Counter();rescues=defaultdict(Counter);punct_winner=Counter()
    for r in valid:
        o=r['outputs'];a=o[g];b=o[g+'_ctrl'];t=r['tests'][g]
        if o['native']['kind']=='reference':
            table[a['kind']+'/'+b['kind']]+=1
            if a['kind']=='punctuation':
                punct_winner['punctuation_starts']+=1
                punct_winner['reference_sole_hue_winner']+=a['hue_winners']==[r['expected']]
        elif o['native']['kind'] in ('other_hue','punctuation'):
            s=rescues[o['native']['kind']]
            s['starts']+=1;s['edit_rescue_control_keeps_id']+=a['kind']=='reference' and t['control_preserves_id']
            s['rotation_rescue_edit_keeps_id']+=b['kind']=='reference' and t['edit_preserves_id']
    side={}
    for endpoint in ('other_hue','punctuation','other'):
        e=c=both=exact=same=0
        for r in starts:
            a=r['outputs'][g];b=r['outputs'][g+'_ctrl'];t=r['tests'][g]
            e+=a['kind']==endpoint and t['control_preserves_id']
            c+=b['kind']==endpoint and t['edit_preserves_id']
            both+=a['kind']==endpoint and b['kind']==endpoint
            same+=a['id']!=r['outputs']['native']['id'] and b['id']!=r['outputs']['native']['id']
            exact+=a['id']==b['id'] and a['kind']==endpoint
        side[endpoint]=dict(edit_only_control_keeps_exact=e,rotation_only_edit_keeps_exact=c,
            both_this_endpoint=both,both_same_exact_target=exact)
    return dict(rows=len(rows),eligible=len(valid),missing=len(rows)-len(valid),reference_starts=len(starts),
        transition_table=dict(table),strict_transitions=side,head_or_group_rescues=rescues,
        edit_to_punctuation_pooled_winners=punct_winner,
        target_margin_median=float(np.median([r['tests'][g]['ctrl_minus_edit_margin'] for r in starts])) if starts else None)


def gate(cases,g,kind):
    splits={};pooled=[]
    for split in ('validation','test'):
        families=defaultdict(dict)
        for r in cases:
            if r['split']==split and r['outputs']['native']['kind']=='reference' and r['tests'][g]['eligible']:
                o=r['outputs']
                families[r['family_id']][r['frame']]=int(o[g]['kind']==kind)-int(o[g+'_ctrl']['kind']==kind)
        complete=[v for v in families.values() if set(v)=={0,1}]
        sums=[sum(v[f] for v in complete) for f in (0,1)]
        pooled.extend(v[0]+v[1] for v in complete)
        splits[split]=dict(two_frame_families=len(complete),net_edit_minus_control_by_frame=sums)
    pos=sum(x>0 for x in pooled);neg=sum(x<0 for x in pooled);ties=pooled.count(0)
    p=float(binomtest(pos,pos+neg).pvalue) if pos+neg else 1.
    return dict(splits=splits,positive=pos,negative=neg,tied=ties,p=p,
        nominated=all(s['two_frame_families']>=16 and min(s['net_edit_minus_control_by_frame'])>0 for s in splits.values()) and p<=.05/6)


MODELS=('baseline','b36','b39','joint')


def prediction(cases,field,colors):
    from threadpoolctl import threadpool_limits
    def target(r,task):
        base=r['outputs']['native']
        if task=='hue':return base['hue']
        return 'colour' if base['hue'] else 'punctuation' if base['kind']=='punctuation' else None
    def fit(train,one,task):
        classes=colors if task=='hue' else ['colour','punctuation']
        cats=sorted({r['category'] for r in train})
        examples=train+[one]
        base=np.array([[r['n_tokens']]+[int(r['category']==c) for c in cats] for r in examples],dtype=float)
        a,b=(np.array([field[r['case_id']][k] for r in examples])[:,:,-1] for k in ('gua36','gua39'))
        yy=np.array([[target(r,task)==c for c in classes] for r in train],dtype=float);mean=yy.mean(0)
        available=mean>0
        pred={}
        for method,xx in zip(MODELS,[base,np.c_[base,a],np.c_[base,b],np.c_[base,a,b]]):
            mu=xx[:-1].mean(0);sd=xx[:-1].std(0);sd[sd<1e-9]=1.
            xx=(xx-mu)/sd;X=xx[:-1]
            learned=np.linalg.solve(X.T@X+np.eye(X.shape[1]),X.T@(yy-mean))
            scores=mean+xx[-1]@learned;scores[~available]=-np.inf
            pred[method]=classes[int(scores.argmax())]
        return pred,[c for c,v in zip(classes,available) if v]
    tests=[r for r in cases if r['split']!='train'];train=[r for r in cases if r['split']=='train']
    outcomes=[]
    with threadpool_limits(limits=1):
        for task in ('format','hue'):
            for r in tests:
                y=target(r,task)
                row=dict(case_id=r['case_id'],family_id=r['family_id'],frame=r['frame'],noun=r['noun'],split=r['split'],task=task,actual=y,parent=r['parent'])
                if y is None or not r['parent']:
                    outcomes.append(row|dict(missing='outside conditional task' if y is None else 'missing unambiguous direct parent lookup'));continue
                fit_rows=[a for a in train if a['frame']!=r['frame'] and a['parent'] and a['parent']!=r['parent']
                    and a['sense']!=r['sense'] and a['noun'].casefold()!=r['noun'].casefold() and a['family_id']!=r['family_id'] and target(a,task) is not None]
                assert len({a['family_id'] for a in fit_rows})==len(fit_rows)
                if len(fit_rows)<16 or len({target(a,task) for a in fit_rows})<2:
                    outcomes.append(row|dict(missing='insufficient training support'));continue
                preds,classes=fit(fit_rows,r,task)
                outcomes.append(row|dict(predictions=preds,train_n=len(fit_rows),train_classes=classes,
                    training_ids=[a['case_id'] for a in fit_rows]))
    def accuracy(data):
        out={}
        for method in MODELS:
            by=defaultdict(lambda:[0,0]);gain=loss=0
            for r in data:
                y=r['actual'];ok=r['predictions'][method]==y;base=r['predictions']['baseline']==y
                by[y][0]+=ok;by[y][1]+=1;gain+=ok and not base;loss+=base and not ok
            correct=sum(t[0] for t in by.values())
            out[method]=dict(correct=correct,n=len(data),micro=correct/len(data) if data else None,
                balanced=float(np.mean([a/b for a,b in by.values()])) if by else None,gained=gain,lost=loss,by_class=by)
        return out
    summary={}
    for task in ('hue','format'):
        sub=[r for r in outcomes if r['task']==task]
        have=[r for r in sub if 'predictions' in r]
        summary[task]=dict(by_split_frame={f'{s}-{f}':accuracy([r for r in have if r['split']==s and r['frame']==f])
            for s in ('validation','test') for f in (0,1)},pooled=accuracy(have),missing=dict(Counter(r['missing'] for r in sub if 'missing' in r)),
            unsupported_targets=sum(r['actual'] not in r['train_classes'] for r in have))
    return outcomes,summary


def pair_results(pairs,by):
    panel=[]
    for p in pairs:
        packet=[]
        for frame in (0,1):
            ids=[v[frame] for v in p['ids']]
            if any(cid not in by for cid in ids):
                packet.append(dict(ids=ids,missing='absent exact row in allowed fixed-layout roster'));continue
            a,b=[by[c] for c in ids]
            assert [a['expected'],b['expected']]==p['expected']
            entry=dict(ids=ids,actual=[a['outputs']['native']['word'],b['outputs']['native']['word']],
                both_reference=all(r['outputs']['native']['kind']=='reference' for r in (a,b)),groups={})
            for g in GROUPS:
                if not all(r['tests'].get(g,{}).get('eligible') for r in (a,b)):
                    entry['groups'][g]=dict(missing='one or both arms missing or failed dose/restore');continue
                entry['groups'][g]=dict(edit=[r['outputs'][g]['kind'] for r in (a,b)],
                    control=[r['outputs'][g+'_ctrl']['kind'] for r in (a,b)])
            packet.append(entry)
        panel.append(p|dict(frames=packet))
    return panel


def compute():
    plan=read(OUT/'protocol.json');spec=plan['analysis']['selection']
    assert digest(plan)==read(OUT/'registration.json')['plan_sha'] and file_sha(OUT/'questions.jsonl')==spec['questions'] and file_sha(OUT/'material.json')==spec['material']
    assert all(file_sha(p)==spec['code'][p.name] for p in (SCRIPT,VIEW,QA))
    qs=lines(OUT/'questions.jsonl');cases,field=observe(qs,spec);by={r['case_id']:r for r in cases}
    forecasts,pstats=prediction(cases,field,spec['colors'])
    pairs=pair_results(read(OUT/'material.json')['pairs'],by)
    summary=dict(cases=len(cases),families=len({r['family_id'] for r in cases}),by_split={},effects={},paired={},nomination={},prediction=pstats,
        primary_parts=list(GROUPS[:3]),new_families=0,shape_pairs=0,fresh_interventions=0,gpu_seconds=0)
    for s in ('train','validation','test'):
        rr=[r for r in cases if r['split']==s]
        summary['by_split'][s]=dict(n=len(rr),native=dict(Counter(r['outputs']['native']['kind'] for r in rr)),
            unique_families=len({r['family_id'] for r in rr}),strong=sum(r['strong'] for r in rr))
    for g in GROUPS:
        test=[r for r in cases if r['tests']]
        summed=summarize_arm(test,g)
        summary['effects'][g]=dict(pooled=summed,strong=summarize_arm([r for r in test if r['strong']],g),
            by_split_frame={f'{s}-{f}':summarize_arm([r for r in test if r['split']==s and r['frame']==f],g)
                            for s in ('validation','test') for f in (0,1)})
        if g in GROUPS[:3]:summary['nomination'][g]={k:gate(cases,g,k) for k in ('other_hue','punctuation')}
        seen=[(p,f) for p in pairs for f in p['frames'] if 'missing' not in f]
        valid=[(p,f) for p,f in seen if 'missing' not in f['groups'][g]]
        summary['paired'][g]=dict(frozen_pairs=len(pairs),frames_with_both_inputs=len(seen),frames_with_valid_arms=len(valid),
            unique_pairs_with_valid_arms=len({tuple(p['keys']) for p,f in valid}),
            valid_and_both_reference=sum(f['both_reference'] for p,f in valid),
            both_reference_preserved_by_edit=sum(f['both_reference'] and f['groups'][g]['edit']==['reference','reference'] for p,f in valid),
            both_reference_preserved_by_control=sum(f['both_reference'] and f['groups'][g]['control']==['reference','reference'] for p,f in valid))
    write_questions(OUT/'case_results.jsonl',cases);write_questions(OUT/'forecasts.jsonl',forecasts)
    save(OUT/'frozen-pair-results.json',pairs);save(OUT/'conclusion.json',summary)
    write_questions(OUT/'native.jsonl',[dict(case_id=c,**field[c]) for c in by])
    lib=REPO/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    template=VIEW.read_text(encoding='utf-8').replace('/*LIB*/',lib.read_text(encoding='utf-8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf-8'))
    payload=dict(cases=cases,fields={k:field[k] for k in by},colors=spec['colors'],units=spec['units'],
                 prompts={r['case_id']:r['prompt'] for r in qs},groups=GROUPS)
    (OUT/'colour-format-3d.html').write_text(template.replace('__DATA__',json.dumps(payload,ensure_ascii=False,allow_nan=False).replace('</','<\\/')),encoding='utf-8')
    print('Recomputed',len(cases),'fixed-layout questions and',len(forecasts),'conditional forecast rows.',flush=True)


def archive():
    assert read(OUT/'browser-check.json')['verified']
    files={'questions.jsonl':'questions','protocol.json':'protocol','case_results.jsonl':'case_results','conclusion.json':'results','native.jsonl':'native_field',
           'forecasts.jsonl':'case_results','frozen-pair-results.json':'case_results','colour-format-3d.html':'derived','runtime.log':'log'}
    for n in ('centre-search.json','preflight.json','registration.json','browser-check.json','material.json'):
        files[n]='reproducibility'
    for p in (SCRIPT,VIEW,QA):
        shutil.copyfile(p,OUT/p.name);files[p.name]='script' if p==SCRIPT else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in files.items()]))
    cli=Client(CENTER,token_file=TOKEN_FILE);center=Center(CENTER,TOKEN_FILE);assert_closed(center)
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json','completed',
        '固定布局按实际首词拆分错色与标点、等幅对照和物理恢复，另存跨父类跨问法预测及缺测。')
    readback(center,OUT,RUN,receipt);print('Private objects verified:',len(receipt['artifacts']),flush=True)


if __name__=='__main__':
    checked_dir(OUT,128*2**20,operation='固定形状选色与标点端点复核')
    {'search':search,'register':register,'compute':compute,'archive':archive}[sys.argv[1]]()
