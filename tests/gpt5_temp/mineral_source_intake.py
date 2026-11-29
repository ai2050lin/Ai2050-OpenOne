"""Check existing archive provenance and fetch only the original, measured USGS spectral release."""
from pathlib import Path
from urllib.parse import urlencode,urlparse
from urllib.request import Request, urlopen
from datetime import datetime,timezone
import hashlib,json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import file_sha

D=ROOT/'tests/gpt5/result/mineral_surface_colour_v1'
ITEM='https://www.sciencebase.gov/catalog/item/586e8c88e4b0f5ce109fccae?format=json'
def history(token):
    checked_dir(D,150*2**20,operation='查重矿物表面样本与颜色对照')
    c=Client(token_file=token);hits=[]
    for k,t in [('method','usgs-v7-visible-mineral-specimens.v1'),('q','矿物'),('q','光谱'),('q','色卡'),('q','样本反射')]:
        v=c.request('/runs?'+urlencode({k:t,'limit':40}));hits.append(dict(key=k,q=t,total=v['total'],items=[{n:r.get(n) for n in ['id','title','reason','state']} for r in v['items']]))
    save(D/'history.json',dict(hits=hits,date=datetime.now(timezone.utc).isoformat(),increment='New real-world source domain: distinct laboratory mineral specimens with identifiable names; measured visible surface reflectance, not streak. Possible alternative to repeated botanical alias studies.'))
    print([(h['q'],h['total']) for h in hits],flush=True)

def fetch():
    h=json.loads((D/'history.json').read_bytes());assert h['hits'][0]['total']==0
    checked_dir(D,150*2**20,operation='读取公开地质样品光谱的发布元数据')
    with urlopen(Request(ITEM,headers={'Accept':'application/json','User-Agent':'AI2050 public-research source inventory'}),timeout=25) as resp:meta=json.load(resp)
    assert meta['id']=='586e8c88e4b0f5ce109fccae'
    file=next(f for f in meta['files'] if f['name']=='ASCIIdata_splib07a.zip')
    url=file.get('downloadUri') or file.get('url');assert url.startswith('https://') and urlparse(url).hostname in ('www.sciencebase.gov','sciencebase.gov','www.usgs.gov','data.usgs.gov')
    source=dict(doi='10.5066/F7RR1WDJ',release_url='https://www.usgs.gov/data/usgs-spectral-library-version-7-data',item=ITEM,uri=url,name=file['name'],size=file.get('size'),checksum=file.get('checksum'),date=datetime.now(timezone.utc).isoformat())
    save(D/'usgs-file.json',source);print(source['name'],source['size'],source['checksum'],flush=True)
    size=source['size'];assert isinstance(size,int) and 0<size<=140*2**20
    dest=D/file['name'];part=dest.with_suffix('.zip.part')
    if not dest.exists():
        with urlopen(Request(url,headers={'User-Agent':'AI2050 public-research source inventory'}),timeout=60) as stream,part.open('wb') as f:
            count=0
            while chunk:=stream.read(2**20):
                count+=len(chunk);assert count<=size;f.write(chunk)
        assert part.stat().st_size==size
        if file.get('checksum'):
            ck=file['checksum'];assert hashlib.file_digest(part.open('rb'),ck['type'].lower()).hexdigest()==ck['value'].lower()
        part.replace(dest)
    assert dest.stat().st_size==size
    source['local_sha256']=file_sha(dest);save(D/'usgs-file.json',source)
    print('spectra source verified',source['local_sha256'],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='fetch':fetch()
