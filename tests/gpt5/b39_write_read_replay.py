"""Check the registered case, both prompts and exact displayed B39 arrays."""
import argparse
import base64
from pathlib import Path
import sys

import numpy as np

import b39_write_read_cross as study
sys.path.insert(0,str(study.ROOT/'tests/glm5'))
from phase3113_replay import VerifiedRuns, archive_path, bind, serve, verify, workspace


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--serve',type=int)
    args=parser.parse_args()
    work=args.directory.resolve(strict=True)
    report=study.cross.read(work/'conclusion.json')
    records=study.cross.lines(work/'case_results.jsonl')
    chosen=next((v['worst'] for v in report.get('panels',{}).values() if v.get('worst')),records[0]['case_id'])
    identity='phase3125-b39-write-read'
    entry=(identity,'蓝黄同题换问法的 B39 写入与读出',str(work),chosen,dict(layer=40,module='mlp',index=study.UNITS[0]))
    runs=VerifiedRuns([entry],phase=3125)
    bind(runs)
    if args.serve:
        serve(runs,args.serve)
        return
    verify(runs)
    forecast=study.cross.read(work/'forecasts.json') if report['state']=='completed' else {}
    for r in records:
        case=r['case_id']
        doc=workspace.manifest(identity,'private',case_id=case)
        assert doc['text']==r['input'] and doc['study']['missing']==r['missing']
        if r['missing']:
            assert not doc['rows'][0]['blocks']
            continue
        i=r['native_row']
        assert doc['rows'][0]['position']==r['position'] and doc['rows'][0]['tokenId']==r['token_id']
        assert doc['study']['effects']==r['effects'] and forecast[case]==r['forecasts']
        clean=r['native_file']
        for name,key,measure,expected in [(clean,'clean','mlp_gate',('gua',i,0)),
                (clean,'donor','mlp_activation',('gua',i^1,2)),
                (clean.replace('clean-','write-'),'GU','residual_intervention',('GU',i))]:
            field=workspace.observation_block(identity,'private',39,key,case_id=case)
            assert field['position']==r['position'] and field['tokenId']==r['token_id']
            if key!='GU':
                assert field['mlpIndices']==study.UNITS
            with np.load(work/name,allow_pickle=False) as z:
                original=z[expected[0]][tuple(expected[1:])]
                np.testing.assert_array_equal(np.frombuffer(base64.b64decode(field['fields'][measure]),'<f4'),original)
    study.save(study.OUT/'private-catalog.json',dict(schema='workspace_publication.v1',archives=list(runs.entries.values())))
    study.save(study.OUT/'3d-readback.json',dict(run=report['run_id'],cases=len(records),missing=sum(bool(r['missing']) for r in records),
               default=chosen,path=archive_path(runs.entries[identity]),receipt=runs.records[report['run_id']]['receipt']['receipt_sha256']))


if __name__=='__main__':
    main()
