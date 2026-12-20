"""P4476 public reference inputs. Only acquire the pinned, non-executable CC BY table. No model calls."""
from pathlib import Path
from p4475_panel import check_write,save,file_sha,need,BASE as OLD,parent
import subprocess,hashlib
BASE=OLD.parent/'p4476';D=BASE/'source'
URL='https://raw.githubusercontent.com/NaturalHistoryMuseum/plant-traits/main/output/raw/ocr-traits/combined.csv'
SHA='e1cfd2d5c518c2061ec91d1a9e8b64fc7ca69389'
F=D/'combined.csv'
def check(data):
    need(hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==SHA,'Git blob version')
if __name__=='__main__':
    check_write(D,2**28)
    D.mkdir(exist_ok=True,parents=True)
    if not F.exists():
        print(parent.now(),'fetch pinned NHM table',flush=True)
        x=subprocess.run(['curl.exe','--silent','--show-error','--fail','--max-time','85','--max-filesize','100000000',
            '--proto','=https',URL],stdout=subprocess.PIPE,check=True).stdout
        check(x)
        with F.open('xb') as f:f.write(x)
    check(F.read_bytes())
    if not (D/'source.json').exists():
        save(D/'source.json',dict(url=URL,sha256=file_sha(F),size=F.stat().st_size,blob=SHA,
            date=parent.now(),license='CC-BY, Natural History Museum, Climate Change AI, Data Extraction and Modelling from Plant Trait Literature',
            reference='https://github.com/NaturalHistoryMuseum/plant-traits',scope='NLP literature extraction, secondary material only'))
    print(file_sha(F),F.stat().st_size,F.open(encoding='utf8').readline()[:70])
