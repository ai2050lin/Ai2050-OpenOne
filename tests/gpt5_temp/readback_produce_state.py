"""Resume the read-only verification of the already finalized pair of runs."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from http.client import IncompleteRead
from pathlib import Path
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request,build_opener

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from deploy.test_archive_client import Client,save
from deploy.research_ingest_bundle import NoRedirect
from produce_state_sources import OUT
from produce_state_index import read
from shared.dist_protocol.test_archive import file_sha

def verify(client,work,a):
    name=a['name'];sha=a['sha256'];total=a['size']
    assert file_sha(work/name)==sha
    digest=hashlib.sha256();done=0
    http=build_opener(NoRedirect())
    for attempt in range(8):
        headers={**client.auth,'Accept-Encoding':'identity','Connection':'close'}
        if done:headers['Range']='bytes='+str(done)+'-'
        url=client.base+'/api/test-archive/objects/'+sha+'?readback='+str(attempt)
        try:
            with http.open(Request(url,headers=headers),timeout=35) as stream:
                if stream.status==206:
                    assert stream.headers['Content-Range']==f'bytes {done}-{total-1}/{total}'
                else:
                    assert stream.status==200
                    digest=hashlib.sha256();done=0
                while chunk:=stream.read1(262144):
                    digest.update(chunk);done+=len(chunk)
                    assert done<=total
            if done==total:
                assert digest.hexdigest()==sha
                return sha
        except HTTPError as e:
            if e.code not in (408,429,500,502,503,504):raise
        except (TimeoutError,ConnectionError,URLError,IncompleteRead):
            pass
        print('retry',name,done,'/',total,'attempt',attempt+1,flush=True)
    raise RuntimeError('Incomplete download: '+name)

def main(w,ew,token):
    client=Client(token_file=token);results={}
    checkpoint=OUT/'readback-progress.json'
    done=read(checkpoint) if checkpoint.is_file() else {}
    for label,path,manifest_name in [('historical',ew,'archive-files.json'),('qwen',w,'review-files.json')]:
        rid=read(path/'conclusion.json')['run'];ack=client.request('/runs/'+rid+'/receipt?verify=true')
        assert ack['run_id']==rid and ack['readback_verified'] and not ack['missing_core_roles']
        local=read(path/'server-receipt.json')
        assert local['receipt_sha256']==ack['receipt_sha256']
        expected={v['path']:file_sha(path/v['path']) for v in read(path/manifest_name)['files'] if v['retention']!='scratch'}
        assert expected=={a['name']:a['sha256'] for a in ack['artifacts']}
        key=rid+'/'+ack['manifest_sha256'];checked=done.setdefault(key,{})
        pending=[a for a in ack['artifacts'] if checked.get(a['name'])!=a['sha256']]
        with ThreadPoolExecutor(max_workers=3) as pool:
            tasks={pool.submit(verify,client,path,a):a for a in pending}
            for task in as_completed(tasks):
                a=tasks[task];checked[a['name']]=task.result()
                save(checkpoint,done)
                print(label,len(checked),'/',len(expected),a['name'],flush=True)
        assert checked==expected
        results[label]=dict(run=rid,sha=ack['receipt_sha256'],items=len(expected),evidence=ack['evidence_status'],missing=ack['missing_core_roles'])
        if label=='historical':assert results[label]==read(OUT/'prior-trials/readback.json')
    save(OUT/'closeout.json',results)

if __name__=='__main__':main(Path(sys.argv[1]).resolve(strict=True),Path(sys.argv[2]).resolve(strict=True),sys.argv[3])
