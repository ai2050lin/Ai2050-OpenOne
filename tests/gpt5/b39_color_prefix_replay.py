"""Link the retrospective six-token record to its original, same-site B39 observations."""
import argparse
import json
from pathlib import Path
import sys
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/glm5'),str(ROOT)]
from phase3113_replay import VerifiedRuns,bind,read,serve,workspace
from deploy.test_archive_client import Client,save

OUT=ROOT/'tests/gpt5/result/b39_color_prefix_audit_v1'
PARENT=OUT.parent/'b39_input_attention_sources_v1'
KEY='phase3135-color-response-format'


def main(args):
    close=read(OUT/'closeout.json');parent=read(PARENT/'closeout.json')
    e=next(r for r in read(workspace.SEED/'catalog.json')['archives'] if r['id']==KEY)
    assert e['analysisRun']==close['run'] and e['run']==parent['run']==close['parent']
    paths=[(i,e['title'],Path(p),e['caseId'],e['location']) for i,p in [(KEY,parent['path']),('derived',close['path'])]]
    records=VerifiedRuns(paths,phase=3135)
    records.entries={KEY:e}
    reg=read(OUT/'registration.json')
    records.records[close['run']].update({k:reg[k] for k in ('reason','decision','source_run_id','preflight_id')})
    bind(records)
    if args.serve:
        return serve(records,args.serve)
    if args.token_file:
        c=Client(token_file=args.token_file)
        filters=dict(decision='analysis_only',target='B39/U16269',method='b39-color-prefix-format.v1')
        h=c.request('/runs?'+urlencode(filters))
        assert any(r['id']==close['run'] for r in h['items'])
        try:
            with c.http.open(Request(c.base+'/api/research/workspace/private/archives/'+KEY,headers=c.auth),timeout=40) as response:
                status=response.status
        except HTTPError as exc:
            if exc.code!=404:raise
            status=exc.code
        save(OUT/'center-readback.json',dict(run=close['run'],receipt=close['receipt'],hits=h['total'],filters=filters,formal_replay_http=status))
    n=0
    for row in map(json.loads,(Path(close['path'])/'case_results.jsonl').read_bytes().splitlines()):
        doc=workspace.manifest(KEY,'private',case_id=row['case_id'])
        packet=doc['study']['formatAudit']
        assert doc['text']==row['input'] and doc['caseId']==row['case_id'] and doc['run']==parent['run']
        assert packet['receipt']==close['receipt'] and doc['receiptSha256']==parent['receipt']
        assert all(packet[k]==row[k] for k in ('step','ended','free_token_ids','first_color','category'))
        assert doc['study']['missing']==row['source_missing'] and doc['rows'][0]['tokenId']==row['token_id']
        n+=1
    save(OUT/'3d-readback.json',dict(cases=n,run=close['run'],receipt=close['receipt'],parent=parent['receipt']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--serve',type=int);p.add_argument('--token-file',type=Path)
    main(p.parse_args())
