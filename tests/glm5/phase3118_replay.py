"""Read back the B39 archive, compare empirical gates and expose the same cases in 3D."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from phase3113_replay import RESULT, VerifiedRuns, bind, read, save, serve, verify, workspace
from phase3116_replay import PendingLocalRuns


def audit(path,summary):
    rows=[json.loads(line) for line in (path/'case_results.jsonl').read_bytes().splitlines()]
    by_id={r['case_id']:r for r in rows}
    assert len(by_id)==len(rows)
    candidate=summary['candidate']
    with np.load(path/'diagnostic-attribution.npz',allow_pickle=False) as source:
        assert np.argsort(-source['scores'],kind='stable')[:64].tolist()==candidate['units']
    output={}
    for panel,modes in summary['effects'].items():
        with np.load(path/(panel+'-b39.npz'),allow_pickle=False) as source:
            ids=source['case_ids'].tolist()
            assert all(by_id[i]['native_row']==j and by_id[i]['panel']==panel for j,i in enumerate(ids))
            assert source['original'].shape==(len(ids),6,64)
            assert source['units'].tolist()==candidate['units']
            count=0
            for i,id in enumerate(ids):
                row=by_id[id]
                for mode,c in row['conditions'].items():
                    assert np.isfinite(source[f'{i}_{mode}']).all()
                    donor=i^1 if mode=='natural' else i
                    np.testing.assert_array_equal(source[f'{i}_{mode}'][3:],source['original'][donor,:3])
                    if 'common_dose' in c:
                        assert set(c['arms'])=={f'{p}{k}' for p in ('top','equal') for k in (1,4,16)}
                        np.testing.assert_allclose(c['common_dose'],min(c['arms'][f'top{k}']['dose'][0]
                                                   for k in (1,4,16)),atol=1e-6)
                    else:
                        for k in (1,16):
                            assert c['arms']['restore'+str(k)]['m']==c['base']
                            assert c['arms']['restore'+str(k)]['token']==c['token']
                        assert c['arms']['write_restore16']['m']==c['base']
                    count+=1
            output[panel]=dict(cases=len(ids),condition_cases=count,estimates={})
        for mode,report in modes.items():
            recalculated={}
            for arm,expected in report['arms'].items():
                families=defaultdict(list)
                for row in (by_id[id] for id in ids):
                    c=row['conditions'].get(mode)
                    if not c:
                        continue
                    v=c['arms'][arm]
                    actual,control=v['dose']
                    if actual<.01 or not .9<=control/actual<=1.1:
                        continue
                    reverse=arm.startswith('block') or arm=='write_block16' or (
                        mode=='natural' and arm not in ('restore1','restore16','write_restore16'))
                    sign=-1 if reverse else 1
                    families[row['family_id']].append(sign*(v['m']-v['control']))
                assert len(families)==expected['n']
                if families:
                    value=float(np.mean([np.mean(group) for group in families.values()]))
                    np.testing.assert_allclose(value,expected['value'],atol=1e-8)
                    recalculated[arm]=value
            output[panel]['estimates'][mode]=recalculated
    return output


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('review',type=Path)
    parser.add_argument('--serve',type=int)
    args=parser.parse_args()
    review=read(args.review)
    path=Path(review['scratch'])
    report=read(path/'conclusion.json')
    dataset=read(path/'protocol.json')['dataset']['id']
    phase,identity,title,folder={
        'color-b39-boundary-14b':(3118,'phase3118-b39-boundary','B39 红蓝临界选词与 MLP 单元','color_b39_boundary_14b_v1'),
        'color-b39-direct':(3119,'phase3119-b39-direct','B39 原单与草稿的临界选词','color_b39_direct_14b_v1'),
        'color-b39-draft-dose':(3120,'phase3120-b39-dose','B39 未签抄页与同剂量写入','color_b39_draft_dose_v1'),
        'color-b39-archived-dose':(3120,'phase3120-b39-archived-dose','B39 同剂量方向与选词','color_b39_archived_dose_v1'),
    }[dataset]
    if dataset=='color-b39-archived-dose' and read(path/'protocol.json')['dataset']['revision']=='2':
        folder='color_b39_archived_dose_v2'
    result_root = RESULT.parent.parent / 'gpt5/result' if phase==3120 else RESULT
    if not path.resolve().is_relative_to(result_root.resolve()):
        raise ValueError('运行原场目录与实验登记目录不一致')
    study=(identity,title,str(path.resolve()),
           report['candidate']['source'],dict(layer=40,module='mlp',index=report['candidate']['units'][0]))
    if review['archive_state']=='server_verified':
        runs=VerifiedRuns([study],phase=phase)
    else:
        runs=PendingLocalRuns(path,review,study)
        runs.entries[study[0]]['phase']=phase
        workspace.observation=runs.observation
    bind(runs)
    if args.serve:
        serve(runs,args.serve)
        return
    out=result_root/folder
    panels=audit(path,report)
    verify(runs)
    save(out/'independent-readback.json',dict(run=report['run_id'],archive=review['archive_state'],panels=panels))
    if review['archive_state']=='server_verified':
        save(out/'private-catalog.json',dict(schema='workspace_publication.v1',archives=list(runs.entries.values())))


if __name__=='__main__':
    main()
