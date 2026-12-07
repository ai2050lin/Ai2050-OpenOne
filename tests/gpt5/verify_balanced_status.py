"""Independent checks of the balanced panel, its advance calls, and optional measurements."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import re

import balanced_status_run as run
from deploy.test_archive_client import Client,save
from scripts.prepare_fleet_release_review import Center
from shared.dist_protocol.test_archive import file_sha


def receipt(folder,token):
    local=run.prior.read(folder/'server-receipt.json')
    client=Client(token_file=token)
    path='/runs/'+local['run_id']+'/receipt?verify=true'
    remote=client.request(path)
    assert remote['archive_state']=='server_verified' and remote['readback_verified']
    assert local['receipt_sha256']==remote['receipt_sha256']
    for obj in remote['artifacts']:
        assert file_sha(folder/obj['name'])==obj['sha256']
    Center('https://server.ai2050.com',token).request('/api/test-archive'+path,public=True,expected=401)
    return remote


def verify_freeze(token):
    out=run.OUT
    remote=receipt(out,token)
    qs=run.prior.lines(out/'questions.jsonl')
    preds={p['case_id']:p for p in run.prior.lines(out/'predictions.private.jsonl')}
    groups=defaultdict(dict)
    distribution=Counter()
    families=defaultdict(Counter)
    flags=defaultdict(Counter)
    pattern=defaultdict(Counter)
    for q in qs:
        lines=q['text'].splitlines()
        record={}
        for line in lines[1:4]:
            key,=re.findall('「([甲乙丁])」',line)
            color,=re.findall('「([绿蓝黄])」',line)
            record[key]=color
        roles={}
        for line in lines[4:7]:
            name,=re.findall('现行|备选|作废',line)
            key,=re.findall('「([甲乙丁])」',line)
            roles[name]=key
        keys=''.join(roles[r] for r in ('现行','备选','作废'))
        colors=''.join(record[k] for k in keys)
        assert (keys,colors)==(q['role_keys'],q['role_colors'])
        assert set(keys)==set('甲乙丁') and set(colors)==set('绿蓝黄')
        p=preds[q['case_id']]
        assert q['input_sha256']==p['input_sha256'] and q['family']==p['family'] and len(p['methods'])==5
        assert len(lines)==8 and q['readout']==len(q['input_ids'])-1
        groups[q['pair_id']][q['status']]=q
        if q['status']=='失效':
            distribution[q['frame'],q['instruction'],keys,colors]+=1
            families[q['family']][colors[0],keys[0]]+=1
            for m,d in p['methods'].items():
                flags[q['frame'],m][d['switch']]+=1
            pattern[q['record_order']+'/'+q['clause_order']][p['methods']['role_address']['switch']]+=1
    assert len(qs)==len(preds)==864 and len(groups)==432 and len(families)==48
    assert len(distribution)==144 and set(distribution.values())=={3}
    assert all(len(v)==9 and set(v.values())=={1} for v in families.values())
    for each in groups.values():
        a,b=each['生效'],each['失效']
        slot,=[i for i,(x,y) in enumerate(zip(a['input_ids'],b['input_ids'],strict=True)) if x!=y]
        assert slot==a['status_slot']==b['status_slot'] and a['text'].replace('状态「生效」','状态「失效」')==b['text']
        for m in preds[a['case_id']]['methods']:
            u,v=[preds[q['case_id']]['methods'][m] for q in (a,b)]
            assert u['switch']==v['switch']==(u['color']!=v['color'])
    report=dict(checked_at=datetime.now().astimezone().isoformat(),run=remote['run_id'],receipt=remote['receipt_sha256'],
        artifacts=len(remote['artifacts']),anonymous_http=401,evidence_status=remote['evidence_status'],
        family_count=len(families),pairs=len(groups),joint_cells=len(distribution),pairs_per_cell=3,
        methods=5,individual_calls=4320,forecast_sha256=file_sha(out/'predictions.private.jsonl'),
        advance_calls_by_frame_method={f+'/'+m:dict(changed=v[True],unchanged=v[False]) for (f,m),v in flags.items()},
        advance_calls_by_record_then_clause={k:dict(changed=v[True],unchanged=v[False]) for k,v in sorted(pattern.items())})
    save(out/'freeze-readback.json',report)
    return report


def verify_measurement(work,token):
    from transformers import AutoTokenizer

    remote=receipt(work,token)
    client=Client(token_file=token)
    p=run.prior.read(work/'protocol.json')
    assert p==run.prior.read(run.OUT/'proposal.json')
    prep=run.prior.read(run.OUT/'server-receipt.json')
    reg=client.request('/runs/'+remote['run_id'])
    assert prep['verified_at']<reg['created']<remote['verified_at']
    frozen={a['name']:a['sha256'] for a in prep['artifacts']}
    assert file_sha(work/'predictions.private.jsonl')==frozen['predictions.private.jsonl']==p['analysis']['selection']['forecast_sha256']
    assert file_sha(work/'questions.jsonl')==frozen['questions.jsonl']
    assert file_sha(run.gate.panel.MODEL/'tokenizer.json')==p['acquisition']['tokenizer_sha256']
    tok=AutoTokenizer.from_pretrained(run.gate.panel.MODEL,local_files_only=True,use_fast=True)
    generation=p['acquisition']['generation']
    eos=set(generation['eos'])
    preds={r['case_id']:r for r in run.prior.lines(work/'predictions.private.jsonl')}
    rows=run.prior.lines(work/'case_results.jsonl')
    groups=defaultdict(dict)
    for r in rows:
        ids=r['tokens']
        assert 0<len(ids)<=generation['max_new_tokens'] and r['first_token']==ids[0]
        assert not eos.intersection(ids[:-1]) and r['ended']==(ids[-1] in eos)
        assert r['ended'] or len(ids)==generation['max_new_tokens']
        assert tok.decode(ids,skip_special_tokens=True).strip()==r['answer']
        groups[r['pair_id']][r['status']]=r
        assert r['input_sha256']==preds[r['case_id']]['input_sha256']
    assert len(groups)==432 and len(rows)==len(preds)==864
    metrics=run.prior.read(work/'conclusion.json')
    counts_by_frame={}
    for frame,result in metrics['frames'].items():
        methods={}
        for method,scores in result['methods'].items():
            confusion=[[0,0],[0,0]]
            exactly=joint=rule_switch=unclass=0
            predicted_switch=predicted_but_unclassified=on_current=off_backup=both_colors=0
            for statuses in groups.values():
                on,off=statuses['生效'],statuses['失效']
                if on['frame']!=frame:
                    continue
                actual=[next((c for c in '绿蓝黄' if r['ended'] and r['answer'] in (c,c+'色')),None) for r in (on,off)]
                estimated=[preds[r['case_id']]['methods'][method]['color'] for r in (on,off)]
                change_call=estimated[0]!=estimated[1]
                predicted_switch+=change_call
                predicted_but_unclassified+=change_call and None in actual
                on_current+=actual[0]==on['role_colors'][0]
                off_backup+=actual[1]==off['role_colors'][1]
                both_colors+=None not in actual
                exactly+=sum(x==y for x,y in zip(actual,estimated))
                joint+=actual==estimated
                rule_switch+=actual==list(on['role_colors'][:2])
                if None in actual:
                    unclass+=1
                else:
                    confusion[int(actual[0]!=actual[1])][int(estimated[0]!=estimated[1])]+=1
            assert confidence_equal(confusion,scores) and scores['exact_rows']==exactly and scores['joint_exact']==joint
            assert result['unclassified']==unclass and result['rule_consistent']==rule_switch
            (tn,fp),(fn,tp)=confusion
            assert predicted_switch==tp+fp+predicted_but_unclassified
            methods[method]=dict(predicted_switch=predicted_switch,tp=tp,fp=fp,fn=fn,tn=tn,
                predicted_switch_unclassified=predicted_but_unclassified,eligible_hits=tp+tn,
                exact_color_rows=exactly,exact_both_colors=joint)
        counts_by_frame[frame]=dict(valid_pairs=both_colors,unclassified=unclass,on_current=on_current,
            off_backup=off_backup,actual_changes=sum(confusion[1]),actual_stays=sum(confusion[0]),
            current_to_backup=rule_switch,other_changes=sum(confusion[1])-rule_switch,methods=methods)
    assert metrics['complete_vocab_steps']==sum(len(r['tokens']) for r in rows)
    summary=dict(checked_at=datetime.now().astimezone().isoformat(),run=remote['run_id'],receipt=remote['receipt_sha256'],
        artifacts=len(remote['artifacts']),evidence_status=remote['evidence_status'],anonymous_http=401,
        freeze_before_measurement=True,overall=metrics['overall'],case_count=len(rows),pairs=len(groups),
        complete_vocab_steps=metrics['complete_vocab_steps'],decoded_rows_verified=len(rows),frames=counts_by_frame,
        folder=work.relative_to(run.prior.ROOT).as_posix())
    save(run.OUT/'measurement-readback.json',summary)
    return summary


def confidence_equal(counts,scores):
    assert counts==scores['confusion_actual_rows_predicted_columns']
    if not all(map(sum,counts)):
        return scores['balanced_accuracy'] is None
    return abs(scores['balanced_accuracy']-(counts[0][0]/sum(counts[0])+counts[1][1]/sum(counts[1]))/2)<1e-12


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--token-file',type=Path,required=True)
    cli.add_argument('--measurement',type=Path)
    args=cli.parse_args()
    if args.measurement:
        print(verify_measurement(args.measurement.resolve(strict=True),args.token_file))
    else:
        r=verify_freeze(args.token_file)
        print('verified all advance calls and balance:',r['individual_calls'],r['joint_cells'],r['receipt'])
