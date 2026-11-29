"""Verify a derived archive against the original native case before exposing it in 3D."""
import argparse
from pathlib import Path
import sys

import b39_blue_yellow_product as study

sys.path.insert(0,str(study.ROOT/'tests/glm5'))
from phase3113_replay import VerifiedRuns,bind,serve,verify,workspace


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--serve',type=int)
    args=parser.parse_args()
    close=study.read(study.OUT/'closeout.json')
    source=study.SOURCE
    derived=Path(close['path'])
    catalog=study.read(workspace.SEED/'catalog.json')['archives']
    entry=next(e for e in catalog if e['id']=='phase3123-blue-yellow')
    if entry['analysisRun']!=close['run'] or entry['run']!=study.PARENT:
        raise ValueError('Wrong native or derived run')
    sources=[(e,entry['title'],str(p),entry['caseId'],entry['location']) for e,p in
             [(entry['id'],source),('derived-proof',derived)]]
    runs=VerifiedRuns(sources,phase=3123)
    runs.entries={entry['id']:entry}
    bind(runs)
    if args.serve:
        serve(runs,args.serve)
        return
    verify(runs)
    doc=workspace.manifest(entry['id'],'private')
    assert len(doc['study']['cases'])==128
    observations=[]
    for color,fit in study.read(derived/'conclusion.json')['fits'].items():
        case=fit['worst']
        one=workspace.manifest(entry['id'],'private',case_id=case)
        result=one['study']['productComparison']
        layer=workspace.observation_block(entry['id'],'private',39,'clean',case_id=case)
        assert result['receipt']==close['receipt'] and result['predicted_native'] and layer['caseId']==case
        assert layer['mlpIndices']==study.UNITS and result['N']-result['C']==result['E']
        observations.append(dict(case=case,position=layer['position'],token=layer['tokenId'],color=color,
                                 values=result,native_sha256=layer['sha256']))
    study.save(study.OUT/'3d-readback.json',dict(cases=len(doc['study']['cases']),worst=observations))


if __name__=='__main__':
    main()
