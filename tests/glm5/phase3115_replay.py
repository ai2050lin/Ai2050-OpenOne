"""Verify the new residual study independently and expose its measured cases in 3D."""

import argparse
import json
from pathlib import Path

import numpy as np

from phase3113_replay import RESULT, VerifiedRuns, bind, read, serve, verify
from deploy.test_archive_client import save


def readback(path, report):
    rows = [json.loads(line) for line in (path/'case_results.jsonl').read_bytes().splitlines()]
    cases = {row['case_id']:row for row in rows}
    assert len(cases)==len(rows)
    results = {key:{'observed':0,'free_correct':0} for key in report['behavior']}
    for row in cases.values():
        panel = next(key for key in results if row['case_id'].startswith('crb-'+key))
        results[panel]['observed'] += 1
        results[panel]['free_correct'] += int(row['free_ended'] and row['free_text'] in row['expected'])
    strongest = None
    representative = None
    for panel, out in results.items():
        assert out['observed']==report['behavior'][panel]['n']
        assert out['free_correct']==report['behavior'][panel]['free_correct']
        filename = path/(panel+'-field.npz')
        if not filename.exists():
            continue
        with np.load(filename,allow_pickle=False) as data:
            ids = data['case_ids'].tolist()
            assert len(ids)==len(set(ids))==out['observed']
            assert all(cases[id][panel]['row']==i for i,id in enumerate(ids))
            if representative is None:
                representative = ids[0]
            margin = [cases[id][panel]['margin'] for id in ids]
            actual = np.column_stack(([item['clean']-item['route'] for item in margin],
                         data['B36_route'][:,2]-data['B36_clean'][:,2]))
            from_source, middle, receiver = (data[key] for key in ('source_write_delta','mid_delta','receiver_delta'))
            doses = np.linalg.norm(from_source,axis=1)
            relative = data['control_dose']/np.maximum(doses,1e-9)
            paired = ((doses>=.01)&(.90<=relative)&(relative<=1.10)).reshape(-1,2).all(1)
            loss = np.array([item['matched']-item['route'] for item in margin])
            estimate = loss.reshape(-1,2).mean(1)[paired]
            out.update(matched_families=int(paired.sum()),
                       source_minus_control=float(estimate.mean()) if estimate.size else None,
                       first_token_changes=sum(cases[id][panel]['top1']['clean']!=cases[id][panel]['top1']['route'] for id in ids),
                       median_source_l2=float(np.median(doses)),
                       median_mid_l2=float(np.median(np.linalg.norm(middle,axis=1))),
                       median_receiver_l2=float(np.median(np.linalg.norm(receiver,axis=1))),
                       median_source_to_receiver_added_l2=float(np.median(np.linalg.norm(receiver-from_source,axis=1))))
            if panel not in report['prediction']:
                continue
            np.testing.assert_allclose(out['source_minus_control'],report['effects'][panel]['effect'],atol=1e-7)
            out['mse'] = {}
            for name in ('source','mid'):
                modes = ('text_dose',name,name+'_rotated')
                for endpoint, sl in (('output',slice(0,1)),('B36',slice(1,None))):
                    mse = [float(np.mean((data['forecast_'+mode][:,sl]-actual[:,sl])**2)) for mode in modes]
                    np.testing.assert_allclose(mse,report['prediction'][panel][name][endpoint]['mse'],atol=1e-7)
                    out['mse'][name+'-'+endpoint] = mse
            a = (data['forecast_mid'][:,1:]-actual[:,1:])**2
            b = (data['forecast_text_dose'][:,1:]-actual[:,1:])**2
            index, unit = np.unravel_index(np.argmax(a-b),a.shape)
            error = float((a-b)[index,unit])
            if panel.startswith('heldout_frame') and (strongest is None or error>strongest['error_gap']):
                strongest = dict(case=ids[index],panel=panel,unit_slot=int(unit),error_gap=error,
                         actual=float(actual[index,unit+1]),direct=float(data['forecast_source'][index,unit+1]),
                         mid=float(data['forecast_mid'][index,unit+1]),baseline=float(data['forecast_text_dose'][index,unit+1]))
    return results, strongest, representative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    parser.add_argument('--serve',type=int,metavar='PORT')
    args = parser.parse_args()
    run = args.run_dir.resolve(strict=True)
    relative = run.relative_to(RESULT)
    report = read(run/'conclusion.json')
    plan = read(run/'protocol.json')
    receipt = read(run/'server-receipt.json')
    result, counter, fallback = readback(run,report)
    case = counter['case'] if counter else fallback
    if not case:
        raise ValueError('行为或采集原因导致无可回放原场')
    units = plan['analysis']['selection']['candidate']
    unit = units[counter['unit_slot']] if counter else units[0]
    if counter:
        counter['unit'] = unit
    study = ('phase3115-residual-bypass','红蓝选源与残差传递',relative.as_posix(),case,
             {'layer':plan['analysis']['selection']['receiver']+1,'module':'mlp','index':unit})
    runs = VerifiedRuns([study],phase=3115)
    bind(runs)
    if args.serve:
        serve(runs,args.serve)
    else:
        verify(runs)
        out = RESULT/'color_residual_bypass_14b_v1'
        save(out/'independent-readback.json',dict(run_id=report['run_id'],receipt=receipt['receipt_sha256'],
             panels=result,counterexample=counter,observed=sum(r['observed'] for r in result.values()),state=report['state']))
        save(out/'private-catalog.json',dict(schema='workspace_publication.v1',archives=list(runs.entries.values())))


if __name__=='__main__':
    main()
