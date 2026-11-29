"""Acquire the checksummed authors' release and keep only the original annotation members."""
from pathlib import Path
from urllib.parse import urlsplit
import hashlib
import io
import json
import tarfile
import time
import sys
import zipfile
import requests
from bird_part_material import OUT, DATA, TAXON, MD5, checked_dir, file_sha, read, save

RAW=OUT/'author-release.tgz.partial'
META=OUT/'annotations'
WANTED={'parts/parts.txt','parts/part_locs.txt','attributes/attributes.txt','attributes/image_attribute_labels.txt','attributes/certainties.txt','attributes/class_attribute_labels_continuous.txt','classes.txt','images.txt','train_test_split.txt','image_class_labels.txt','README','README.txt','attributes.txt','image_attribute_labels.txt','certainties.txt'}

def log(s):
    print(s,flush=True)
    with (OUT/'download.log').open('a',encoding='utf8') as f:f.write(time.strftime('%H:%M:%S ')+s+'\n')

def download():
    checked_dir(OUT,3*2**30,operation='外部鸟类标注分批下载')
    assert read(OUT/'registration.json')['state']=='running'
    endpoints=[DATA,'https://data.caltech.edu/api/records/65de6-vp158/files/CUB_200_2011.tgz/content',
               'https://data.caltech.edu/records/20098/files/CUB_200_2011.tgz']
    start=time.monotonic();last=start
    log('Starting verified CUB release; temporary archive on D, images never extracted.')
    for attempt in range(8):
        completed=RAW.stat().st_size if RAW.is_file() else 0
        if completed and (OUT/'download-size.json').exists() and completed==read(OUT/'download-size.json')['bytes']:break
        try:
            url=endpoints[attempt%len(endpoints)]
            with requests.get(url,params={'download':'1','sourcecheck':str(time.time_ns())},headers={'Range':f'bytes={completed}-','Accept-Encoding':'identity'},stream=True,timeout=(12,50)) as response:
                response.raise_for_status()
                if response.status_code==206:
                    span,total=response.headers['Content-Range'].split('/')
                    assert int(span.split()[1].split('-')[0])==completed
                    size=int(total)
                else:
                    completed=0;size=int(response.headers.get('Content-Length') or 0)
                assert size==0 or 900_000_000<size<1_400_000_000
                if size:save(OUT/'download-size.json',dict(bytes=size))
                log(f'Author release HTTP {response.status_code}, {completed}/{size or "unknown"} bytes, host {urlsplit(response.url).hostname}')
                with RAW.open('ab' if completed else 'wb') as out:
                    for b in response.iter_content(1024*1024):
                        if not completed and b[:2]!=b'\x1f\x8b':raise ValueError('non-gzip response')
                        out.write(b);completed+=len(b);assert completed<1_400_000_000
                        if time.monotonic()-last>=25:
                            elapsed=time.monotonic()-start;remain=(size-completed)*elapsed/max(1,completed) if size else None
                            log(f'download {completed}/{size or "unknown"} elapsed {elapsed:.0f}s ETA {round(remain) if remain is not None else "unknown"}s');last=time.monotonic()
                if size and completed!=size:raise IOError('incomplete HTTP response')
                break
        except (requests.RequestException,ValueError,IOError) as exc:
            code=getattr(getattr(exc,'response',None),'status_code',None)
            log(f'Attempt {attempt+1}, {type(exc).__name__}, HTTP {code}; retained bytes {RAW.stat().st_size if RAW.exists() else 0}')
    if not RAW.exists():raise IOError('No release bytes obtained')
    with RAW.open('rb') as f:actual=hashlib.file_digest(f,'md5').hexdigest()
    if actual!=MD5:raise IOError('release digest differs from authors MD5; retain partial for recovery')
    save(OUT/'source-release.json',dict(url=DATA,md5=actual,sha256=file_sha(RAW),bytes=RAW.stat().st_size))
    checked_dir(META,250*2**20,operation='仅保存标注表')
    with tarfile.open(RAW,'r|gz') as arc:
        for m in arc:
            if not m.isfile():continue
            rel=m.name.removeprefix('./').removeprefix('CUB_200_2011/')
            if rel not in WANTED:continue
            dest=META/rel;dest.parent.mkdir(parents=True,exist_ok=True)
            data=arc.extractfile(m).read();assert len(data)==m.size;dest.write_bytes(data)
            log(f'extracted author annotation {rel} {m.size}')
    checked={p.relative_to(META).as_posix():file_sha(p) for p in META.rglob('*') if p.is_file()}
    assert {'classes.txt','images.txt','image_class_labels.txt','train_test_split.txt','parts/part_locs.txt','attributes/image_attribute_labels.txt'}<=set(checked)
    save(OUT/'annotation-hashes.json',checked)
    log(f'Annotation extraction verified: {len(checked)} files.')

def taxon():
    checked_dir(META,4*2**20,operation='读取公开科研鸟名对照')
    q=requests.get(TAXON,timeout=35);q.raise_for_status()
    assert len(q.content)>50000 and b'Scientific Name' in q.content
    (META/'usgs-bbl.html').write_bytes(q.content)
    save(OUT/'taxonomy-source.json',dict(url=TAXON,sha=file_sha(META/'usgs-bbl.html')))

if __name__=='__main__':
    if sys.argv[1]=='download':download()
    elif sys.argv[1]=='taxon':taxon()
