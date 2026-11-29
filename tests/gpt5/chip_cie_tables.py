"""Resume downloading the unchanged CIE tables using the publisher's file paths."""
from hashlib import md5
import requests
from chip_d50_transfer import D,CIE,file_sha,read,save

def fetch():
    assert read(D/'registration.json')['state']=='running'
    receipt={}
    for name,want in CIE.items():
        url='https://files.cie.co.at/Publications-datasets/'+name
        data=requests.get(url,timeout=(10,30));data.raise_for_status()
        assert md5(data.content).hexdigest()==want
        p=D/name;p.write_bytes(data.content);receipt[name]=dict(url=url,md5=want,sha256=file_sha(p))
    save(D/'resolved-source.json',receipt)
if __name__=='__main__':fetch()
