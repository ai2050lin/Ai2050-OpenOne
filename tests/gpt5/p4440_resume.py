"""Lossless recovery of case rows after HTTP 507. Refuse to overwrite a final."""
from p4429_prepare import HERE,read,save,check_write,file_sha
from deploy.test_archive_client import Client
from pathlib import Path
import gzip,sys,json
src=HERE/'result/p4440/cross'
check_write(src,4194304)
client=Client(token_file=Path(sys.argv[1]))
rid=read(src/'reproducibility.json')['run_id']
assert rid=='p4440-cross-1797613580310444600'
assert not client.request('/runs/'+rid).get('final')
m=read(src/'archive-files.json')
for a in m['files']:
    if a['role']=='case_results':
        old=src/a['path']
        a['path']+='.gz'
        new=src/a['path']
        new.write_bytes(gzip.compress(old.read_bytes(),mtime=0))
        assert gzip.decompress(new.read_bytes())==old.read_bytes()
p=src/'archive-gzip.json'
save(p,m)
r=client.submit(rid,p,'completed',json.dumps(read(src/'conclusion.json'),ensure_ascii=False))
print(rid,r['archive_state'],r['readback_verified'])
