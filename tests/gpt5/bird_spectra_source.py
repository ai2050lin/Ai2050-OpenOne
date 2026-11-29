"""Pin the original BirdColorBase spectral files and search prior reference work."""
from pathlib import Path
from urllib.parse import urlencode,quote
import requests
import subprocess
import sys
from bird_part_material import ROOT,Client,checked_dir,save,read,digest,file_sha

OUT=ROOT/'tests/gpt5/result/bird_spectra_v1'
METHOD='avian-source-specimen-spectrum-transfer.v1'
REPO='BirdColorBase/home'
API='https://api.github.com/repos/'+REPO
def inventory(token):
    checked_dir(OUT,3*2**30,operation='鸟类光谱原始版本与物体部位研究查重')
    c=Client(token_file=token);hits=[]
    for k,v in [('method',METHOD),('q','BirdColorBase'),('q','反射光谱'),('q','鸟种和身体部位'),('q','矿物')]:
        z=c.request('/runs?'+urlencode({k:v,'limit':10}));hits.append(dict(query=[k,v],total=z['total'],runs=[y['id'] for y in z['items']]))
    save(OUT/'search.json',hits)
    if hits[0]['total']:raise ValueError('Inspect and reuse prior formal record')
    git=['git','-c','credential.helper=','-c','protocol.version=2'];checkout=OUT/'source-tree.git'
    if not checkout.exists():subprocess.run(git+['init','-q','--bare',str(checkout)],check=True)
    public=git+['--git-dir='+str(checkout)]
    subprocess.run(public+['fetch','-q','--depth=1','--filter=blob:none','https://github.com/'+REPO+'.git','refs/heads/main'],timeout=60,check=True)
    sha=subprocess.check_output(public+['rev-parse','FETCH_HEAD'],text=True).strip()
    listing=subprocess.check_output(public+['ls-tree','-r',sha],text=True)
    files=[]
    for row in listing.splitlines():
        header,name=row.split('\t',1);mode,kind,blob=header.split()
        if kind=='blob' and (name.startswith('Data_from_each_Research_Group/') or name in ('LICENSE','README.md')):
            files.append(dict(path=name,size=None,git_blob=blob))
    assert files
    save(OUT/'source-tree.json',dict(repo=REPO,commit=sha,files=files,url='https://github.com/'+REPO+'/tree/'+sha))
    for f in files:print(f['size'],f['path'],flush=True)
if __name__=='__main__':inventory(sys.argv[1])
