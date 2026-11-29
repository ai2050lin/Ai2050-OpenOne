"""Save the formal index receipt before acquiring pinned, part-labelled plant references."""
from datetime import datetime
from pathlib import Path
import sys
from urllib.parse import urlencode
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.test_archive_client import Client,save
from deploy.storage_policy import checked_dir

out=checked_dir(ROOT/'tests/gpt5/result/plant_part_color_material_v1',2*2**30,operation='核对独立有部位标注的植物颜色资料')
c=Client(token_file=Path(sys.argv[1]));reports=[]
for query in (dict(method='real-plant-organ-colour.v1'),dict(q='AusTraits'),dict(q='花色'),dict(q='部位颜色'),dict(q='植物颜色')):
    r=c.request('/runs?'+urlencode(query|dict(limit=40)))
    reports.append(dict(query=query,total=r['total'],items=[dict(id=v['id'],title=v['plan']['title'],method=v['plan']['analysis']['method_version'],state=v['archive_state']) for v in r['items']]))
history=c.request('/history?'+urlencode(dict(q='植物颜色',limit=30)))
save(out/'center-history.json',dict(queries=reports,history=history,date=datetime.now().astimezone().isoformat(),scope='indexed records only'))
print([(r['query'],r['total']) for r in reports],history['total'])
