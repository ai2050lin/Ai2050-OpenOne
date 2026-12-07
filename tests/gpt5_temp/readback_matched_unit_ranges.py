"""Read the same official revision in bounded ranges; verify every returned byte against its signed object."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from hashlib import sha256
import os
from pathlib import Path
import sys
from time import monotonic,sleep
from urllib.request import Request,build_opener
from urllib.error import URLError
from http.client import IncompleteRead

root=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path.insert(0,str(root/'tests/gpt5'))
import fixed_colour_matched_units as s
from deploy.research_ingest_bundle import NoRedirect
from c022_b28_b38_preflight import check_sealed


def main():
    loc=s.read(s.OUT/'run-location.json');run=loc['run_id'];record=Path(loc['record'])
    work=Path(s.read(record/'review.json')['scratch'])
    cli=s.Client(s.CENTER,token_file=s.TOKEN_FILE);center=s.Center(s.CENTER,s.TOKEN_FILE)
    receipt=cli.request('/runs/'+run+'/receipt?verify=true')
    assert receipt==s.read(work/'server-receipt.json') and receipt['readback_verified'] and len(receipt['artifacts'])==24
    s.assert_closed(center);center.request('/api/test-archive/runs/'+run,public=True,expected=401)
    field=next(a for a in receipt['artifacts'] if a['role']=='native_field')
    center.request('/api/test-archive/objects/'+field['sha256'],public=True,expected=401)
    path=s.OUT/'readback-ranges.json'
    proof=s.read(path) if path.exists() else dict(receipt=receipt['receipt_sha256'],ranges={})
    assert proof['receipt']==receipt['receipt_sha256'];parts=[];size=512*1024
    for a in receipt['artifacts']:
        assert s.file_sha(work/a['name'])==a['sha256'] and (work/a['name']).stat().st_size==a['size']>0
        for start in range(0,a['size'],size):parts.append((a,start,min(a['size'],start+size)-1))
    def part(args):
        a,start,end=args;key=f"{a['sha256']}:{start}-{end}"
        with (work/a['name']).open('rb') as f:
            f.seek(start);expected=f.read(end-start+1)
        h=sha256(expected).hexdigest()
        if proof['ranges'].get(key)==h:return key,h
        req=Request(s.CENTER.rstrip('/')+'/api/test-archive/objects/'+a['sha256'],headers={**cli.auth,'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
        for attempt in range(3):
            try:
                with build_opener(NoRedirect()).open(req,timeout=35) as response:
                    if response.status==206:
                        assert response.headers['Content-Range']==f"bytes {start}-{end}/{a['size']}"
                        data=response.read(len(expected)+1)
                    elif response.status==200:
                        whole=response.read(a['size']+1)
                        assert len(whole)==a['size'] and sha256(whole).hexdigest()==a['sha256']
                        data=whole[start:end+1]
                    else:raise ValueError(f'object response {response.status}')
                    assert data==expected
                return key,h
            except (TimeoutError,URLError,IncompleteRead) as exc:
                if attempt==2:raise
                print('Retry',a['name'],start,type(exc).__name__,flush=True);sleep(attempt+1)
    begun=monotonic()
    print('Private readback',len(parts),'ranges,',len(proof['ranges']),'previously verified.',flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for done,future in enumerate(as_completed([pool.submit(part,p) for p in parts]),1):
            key,h=future.result();proof['ranges'][key]=h
            s.save(path,proof)
            if done%8==0 or done==len(parts):print(done,'/',len(parts),'in',round(monotonic()-begun,1),'seconds',flush=True)
    check_sealed(center);center.request('/api/test-archive/runs/c022-goodfire-b28-real-gu-120-v1-independent',expected=404)
    s.save(s.OUT/'readback.json',dict(run_id=run,receipt_sha256=receipt['receipt_sha256'],all_objects_read_back=True,
        objects=[a['name'] for a in receipt['artifacts']],verified_ranges=len(parts),anonymous_status=401,external_participation=False,old_confirmations_and_v3_sealed=True))
    s.save(s.OUT/'server-receipt.json',receipt)
    for n in ('conclusion.json','case_results.jsonl','matched-3d.html','matching.json','selected-raw.json','browser-recheck.json','independent-replay-audit.json'):
        if not (s.OUT/n).exists():os.link(work/n,s.OUT/n)
    print('Full byte verification complete.',flush=True)


if __name__=='__main__':main()
