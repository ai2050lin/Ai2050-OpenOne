"""Record indexed precedents for the alias and organ identity experiment."""
from datetime import datetime
from pathlib import Path
import sys
from urllib.parse import urlencode
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.test_archive_client import Client,save
from deploy.storage_policy import checked_dir
out=checked_dir(ROOT/'tests/gpt5/result/plant_alias_organ_v1',3*2**30,operation='物种别名与器官颜色科研预检')
c=Client(token_file=Path(sys.argv[1]));log=[]
for path,queries in [('/runs',[{'method':'plant-alias-organ-identity.v1'},{'method':'real-plant-organ-colour.v1'},{'q':'俗名'},{'q':'学名'},{'q':'同指识别'},{'q':'器官颜色'}]),('/history',[{'q':v} for v in ('同名','译名','俗名','学名','物种识别','器官颜色')])]:
    for q in queries:
        r=c.request(path+'?'+urlencode(q|dict(limit=25)))
        log.append(dict(path=path,query=q,total=r['total'],items=[dict(id=v['id'],title=v.get('title') or v.get('plan',{}).get('title'),state=v.get('state')) for v in r['items']]))
save(out/'center-history.json',dict(queried=datetime.now().astimezone().isoformat(),result=log))
print([(v['query'],v['total']) for v in log])
