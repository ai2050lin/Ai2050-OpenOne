"""Recover the original publication using the versioned full 2012 original release."""
from hashlib import sha1,sha256
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse
from unittest.mock import patch
import subprocess
import requests
import flag_diagonal_reference as ref

D=ref.D
REV='c312bd8413913dfae71bfd895330415cd21824bb'
REPO='la-sangliere/worldex-2012'
RAW=f'https://raw.githubusercontent.com/{REPO}/{REV}/'
def run():
    assert ref.read(D/'reference-registration.json')['state']=='running'
    tree=subprocess.check_output(['git','-C',str(D/'factbook-tree.git'),'ls-tree','-r','-z',REV])
    files={row.split(b'\t',1)[1].decode():row.split(b'\t',1)[0].split()[-1].decode() for row in tree.split(b'\x00') if row}
    def original(name):
        for i in range(3):
            try:
                rg=requests.get(RAW+name,timeout=(10,30));rg.raise_for_status();break
            except requests.RequestException:
                if i==2:raise
        raw=rg.content;assert sha1(b'blob '+str(len(raw)).encode()+b'\x00'+raw).hexdigest()==files[name]
        return raw
    raw=original('docs/flagsoftheworld.html');(D/'factbook-2012-index.html').write_bytes(raw)
    parser=ref.FlagIndex();parser.feed(raw.decode('utf8',errors='replace'))
    jobs={}
    for q in ref.rows(D/'source-questions.jsonl'):
        item=q['source']
        if not item:continue
        record=parser.items.get(ref.norm(item['published_name']))
        if not record:continue
        assert record['published_name']==item['published_name'] and record['url'].split('/')[-1]==item['url'].split('/')[-1]
        path='graphics/flags/large/'+record['url'].split('/')[-1]
        if path in files:jobs[q['iso']]=dict(name=record['published_name'],path=path,git_blob=files[path],url=RAW+path)
    patchplan=dict(reason='MIT preserved the name/filename catalogue but its large images returned HTTP 404. Transfer observations are explicitly based on the fixed 2012 edition only when its original index exactly confirms the same name and file. Unavailable source pairs remain missing.',first_mirror=ref.URL,release=REV,index_sha256=sha256(raw).hexdigest(),jobs=jobs)
    if (D/'source-amendment.json').exists():assert patchplan==ref.read(D/'source-amendment.json')
    else:ref.save(D/'source-amendment.json',patchplan)
    def fetch(q):
        j=jobs.get(q['iso'])
        if not j:return None
        path=D/'factbook'/(q['iso']+'.gif')
        if path.exists():raw=path.read_bytes()
        else:
            raw=original(j['path']);assert raw.startswith(b'GIF');path.write_bytes(raw)
        assert sha1(b'blob '+str(len(raw)).encode()+b'\x00'+raw).hexdigest()==j['git_blob']
        return sha256(raw).hexdigest()
    with patch.object(ref,'fetch',fetch):ref.run()
if __name__=='__main__':run()
