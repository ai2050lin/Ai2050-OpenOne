"""Download base Llama, verify Meta's Git blobs + LFS SHA256, publish atomically."""
import sys, json, hashlib, time, concurrent.futures as cf
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.storage_policy import check_write
OUT=check_write(ROOT/'tests/gpt5/result/p4695',1<<20)
OUT.mkdir(exist_ok=True)
TARGET=check_write(ROOT/'models/hf/Llama-3.1-8B')
STAGE=TARGET.with_name('.Llama-3.1-8B.p4695')
HF='https://huggingface.co/api/models/meta-llama/Llama-3.1-8B/revision/d04e592bb4f6aa9cfee91e2e20afa771667e1d4b'
MS='https://www.modelscope.cn/api/v1/models/LLM-Research/Meta-Llama-3.1-8B/repo'
manifest=OUT/'meta.json'
def getlist():
    if not manifest.exists():
        r=requests.get(HF+'?blobs=true',timeout=35)
        r.raise_for_status()
        meta=r.json()
        assert meta['sha']==HF.split('/')[-1]
        items={i['rfilename']:i for i in meta['siblings'] if '/' not in i['rfilename'] and not i['rfilename'].startswith('.')}
        assert len(items)==13 and sum('lfs' in i for i in items.values())==4
        manifest.write_text(json.dumps(dict(official=HF,source=MS,files=items),indent=2),'utf8')
    return json.loads(manifest.read_text('utf8'))['files']
def verify(path,it):
    assert path.stat().st_size==it['size'],path
    h=hashlib.sha256()
    g=hashlib.sha1(f"blob {it['size']}\0".encode()) if 'lfs' not in it else None
    with path.open('rb') as f:
        while buf:=f.read(4<<20):
            h.update(buf)
            if g:g.update(buf)
    if g: assert g.hexdigest()==it['blobId'],path
    else: assert h.hexdigest()==it['lfs']['sha256'],path
    return h.hexdigest()
def fetch(name):
    it=files[name]
    file=base/name
    if file.exists():return verify(file,it)
    if base==TARGET or '--verify' in sys.argv:raise FileNotFoundError(file)
    p=base/(name+'.part')
    for attempt in range(12):
        n=p.stat().st_size if p.exists() else 0
        if n==it['size']:break
        try:
            check_write(p,it['size']-n)
            with requests.get(MS,params={'Revision':'master','FilePath':name},headers={'Range':f'bytes={n}-{it["size"]-1}','Accept-Encoding':'identity'},stream=True,timeout=(20,75)) as r:
                ranged='Content-Range' in r.headers
                if r.status_code in (200,206) and ranged:
                    # ModelScope sometimes serves a correct partial range with HTTP 200.
                    if r.headers['Content-Range']!=f'bytes {n}-{it["size"]-1}/{it["size"]}':raise ValueError('range')
                elif r.status_code==200:
                    # Some non-LFS files only support a complete GET.
                    if int(r.headers.get('Content-Length',it['size']))!=it['size']:raise ValueError('length')
                else:raise ValueError(r.status_code)
                with p.open('ab' if ranged else 'wb') as f:
                    for chunk in r.iter_content(1<<20):
                        if f.tell()+len(chunk)>it['size']:raise ValueError('overflow')
                        f.write(chunk)
            if p.stat().st_size==it['size']:break
        except (requests.RequestException,ValueError) as e:
            print('retry',name,n,type(e).__name__,str(e)[:12] if isinstance(e,ValueError) else '',flush=True)
            time.sleep(min(20,2**attempt))
    digest=verify(p,it)
    p.rename(file)
    print('verified',name,flush=True)
    return digest
if __name__=='__main__':
    files=getlist()
    base=TARGET if TARGET.exists() else STAGE
    total=sum(i['size'] for i in files.values())
    def progress():return sum(f.stat().st_size for f in base.glob('*') if f.is_file())
    start=time.monotonic()
    n0=progress()
    check_write(base,max(0,total-n0))
    if '--verify' not in sys.argv:base.mkdir(exist_ok=True)
    def log(msg):
        dt=time.monotonic()-start
        n=progress()
        speed=(n-n0)/max(.01,dt)
        line=f'{msg} {n}/{total} bytes, {dt:.0f}s, {speed/1e6:.2f} MB/s, ETA {(total-n)/speed if speed else -1:.0f}s'
        print(line,flush=True)
        with (OUT/'progress.log').open('a',encoding='utf8') as f:print(line,file=f)
    log('start')
    with cf.ThreadPoolExecutor(5) as pool:
        tasks={name:pool.submit(fetch,name) for name in sorted(files,key=lambda k:-files[k]['size'])}
        while cf.wait(tasks.values(),timeout=25).not_done:
            log('transfer/check')
            check_write(base,max(0,total-progress()))
        hashes={k:v.result() for k,v in tasks.items()}
    if base==STAGE:
        assert {x.name for x in base.iterdir()}==set(files)
        base.rename(TARGET)
        base=TARGET
    log('verified')
    (OUT/'sha256.json').write_text(json.dumps(hashes,indent=2),'utf8')
