"""Verify late MLP estimates and recoveries, then serve the real archived 3D study."""

import argparse
import json
from pathlib import Path

import numpy as np

from phase3113_replay import RESULT, VerifiedRuns, bind, read, serve, verify, workspace
from deploy.test_archive_client import save
from deploy.workspace_study_replay import read_study_case
from shared.dist_protocol.test_archive import digest, file_sha


class PendingLocalRuns(VerifiedRuns):
    """Bind original bytes to a local manifest without claiming a center receipt."""

    def __init__(self,path,review,study):
        identity,title,_,case,location=study
        if Path(review['scratch']).resolve()!=path or review['returncode']!=0 or review['archive_state']!='pending_upload':
            raise ValueError('only a completed local run with pending upload can be previewed')
        run,plan=review['server_run_id'],read(path/'protocol.json')
        if read(path/'conclusion.json')['run_id']!=run or file_sha(path/'questions.jsonl')!=plan['dataset']['questions_file_sha256']:
            raise ValueError('local conclusion or frozen input identity differs')
        self.objects,self.entries,self.records={},{},{}
        artifacts=[]
        for entry in read(path/'archive-files.json')['files']:
            source=(path/entry['path']).resolve(strict=True)
            if source.parent!=path:
                raise ValueError('artifact outside verified local directory')
            sha=file_sha(source)
            self.objects[sha]=source
            artifacts.append(dict(name=entry['path'],role=entry['role'],size=source.stat().st_size,
                                  sha256=sha,availability='local_verified'))
        receipt=dict(schema='local_pending_manifest.v1',run_id=run,plan_sha256=digest(plan),
                     artifacts=artifacts,evidence_status='local_pending_upload')
        receipt['receipt_sha256']=digest(receipt)
        self.records[run]=dict(id=run,plan=plan,archive_state='pending_upload',state='completed',receipt=receipt)
        snapshot=plan['acquisition']['model_snapshot']
        self.entries[identity]=dict(id=identity,title=title,phase=3116,run=run,caseId=case,location=location,
            snapshot=snapshot,presentation='native_study',visibility='private')
        self.models=[m for m in read(workspace.SEED/'catalog.json')['models'] if m['model_snapshot']==snapshot]

    def observation(self, identity, visibility, revision='', selection=None, case_id=''):
        if visibility!='private':
            raise FileNotFoundError('local preview is scoped to the study only')
        entry=self.entries[identity]
        return read_study_case(self,self.get(entry['run']),entry,self.models[0],selection,case_id)


def independent(path,report):
    all_rows=[json.loads(l) for l in (path/'case_results.jsonl').read_bytes().splitlines()]
    records={row['case_id']:row for row in all_rows}
    if len(records)!=len(all_rows):
        raise ValueError('duplicate measured case')
    replay={}
    for panel in ('discovery','diagnostic','confirm','new_frame','factor-confirm','factor-new_frame'):
        filename=path/(panel+'-field.npz')
        if not filename.is_file():
            continue
        with np.load(filename,allow_pickle=False) as source:
            ids=source['case_ids'].tolist()
            rows=[records[case][panel] for case in ids]
            assert [r['row'] for r in rows]==list(range(len(ids)))
            closure=source['initial']+source['writes'].sum(axis=(1,2))-source['final_delta']
            completion=source['initial_score']+source['scores'].sum(axis=(1,2))-source['float32_change']
            result=dict(cases=len(ids),maximum_residual_closure=float(np.linalg.norm(closure,axis=-1).max()),
                        attribution_closure_p95=float(np.quantile(abs(completion),.95)),effects={})
            if panel in report['attribution']:
                np.testing.assert_allclose(result['maximum_residual_closure'],report['attribution'][panel]['max_additive'],atol=1e-6)
                np.testing.assert_allclose(result['attribution_closure_p95'],report['attribution'][panel]['line_integral_p95'],atol=1e-6)
            effects=report['causal'].get(panel)
            if panel.startswith('factor-'):
                effects=report['factor'][panel.removeprefix('factor-')]['effects']
            for arm,expected in (effects or {}).items():
                dose=source['dose_'+arm]
                ratio=dose[:,1]/np.maximum(dose[:,0],1e-9)
                ok=((dose[:,0]>=.01)&(.9<=ratio)&(ratio<=1.10)).reshape(-1,2).all(1)
                margin=np.asarray([r['margin'][arm]-r['margin'][arm+'_control'] for r in rows])
                actual=margin.reshape(-1,2).mean(1)[ok]
                estimate=float(actual.mean()) if len(actual) else None
                assert int(ok.sum())==expected['matched_families']
                if estimate is None:
                    assert expected['effect'] is None
                else:
                    np.testing.assert_allclose(estimate,expected['effect'],atol=1e-6)
                result['effects'][arm]=dict(families=int(ok.sum()),estimate=estimate)
            if panel=='diagnostic':
                case=report['diagnostic_case']
                i=ids.index(case)
                chosen=rows[i]['top1']
                result['flip_case']=case
                result['restorations']={}
                margins=rows[i]['margin']
                for arm,token in chosen.items():
                    if not arm.startswith('B') or arm.endswith('_control'):
                        continue
                    target,control=source['dose_'+arm][i].tolist()
                    if target<.01 or not .9<=control/max(target,1e-9)<=1.10:
                        continue
                    if token==chosen['clean'] and chosen[arm+'_control']!=chosen['clean']:
                        result['restorations'][arm]=dict(margin=margins[arm],control=margins[arm+'_control'],
                            dose_ratio=control/target,output_token=int(token))
            replay[panel]=result
    return replay


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    parser.add_argument('--serve',type=int,metavar='PORT')
    parser.add_argument('--local-pending',type=Path,metavar='ROUTINE_REVIEW')
    args=parser.parse_args()
    path=args.run_dir.resolve(strict=True)
    relative=path.relative_to(RESULT)
    report=read(path/'conclusion.json')
    audit=independent(path,report)
    if 'diagnostic' in audit:
        case=audit['diagnostic']['flip_case']
        repaired=audit['diagnostic']['restorations']
        if repaired:
            first=max(repaired,key=lambda key:repaired[key]['margin']-repaired[key]['control'])
            block=int(first[1:].split('_')[0])
        else:
            block=report['candidate']['mlp']
    else:
        with np.load(path/'discovery-field.npz',allow_pickle=False) as pack:
            case=pack['case_ids'][0].item()
        block=32
    study=('phase3116-late-mlp','B32 后的注意力与 MLP 写入',relative.as_posix(),case,
           dict(layer=block+1,module='hs',index=0))
    if args.local_pending:
        runs=PendingLocalRuns(path,read(args.local_pending),study)
    else:
        runs=VerifiedRuns([study],phase=3116)
    bind(runs)
    if args.local_pending:
        workspace.observation=runs.observation
    receipt=runs.get(report['run_id'])['receipt']
    if args.serve:
        serve(runs,args.serve)
    else:
        verify(runs)
        out=RESULT/'color_late_mlp_14b_v1'
        save(out/'independent-readback.json',dict(run_id=report['run_id'],state=report['state'],
             availability='local_pending_upload' if args.local_pending else 'server_verified',
             receipt=receipt['receipt_sha256'],panels=audit))
        if not args.local_pending:
            save(out/'private-catalog.json',dict(schema='workspace_publication.v1',archives=list(runs.entries.values())))


if __name__=='__main__':
    main()
