"""Check registered naming/context and pre-B39 sources before choosing a new experiment."""
from datetime import datetime
from pathlib import Path
import sys
from urllib.parse import urlencode

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.test_archive_client import Client,save

client=Client(token_file=Path(sys.argv[1]))
out=Path(sys.argv[2])
query_specs=[{'method':'b39-object-color-naming-context.v1'},
             {'method':'b39-preblock-color-source.v1'},
             {'target':'B39/U16269'},{'q':'color_reuse'},{'q':'scope-binding'},
             {'q':'典型色'},{'q':'现实颜色'},{'q':'来源选择'}]
results=[]
for params in query_specs:
    response=client.request('/runs?'+urlencode({**params,'limit':100}))
    matches=[]
    for row in response['items']:
        acq=row['plan']['acquisition']
        matches.append(dict(run=row['id'],title=row['plan']['title'],method=row['plan']['analysis']['method_version'],
                            state=row['state'],archive=row['archive_state'],decision=row['decision'],
                            model=acq['model_snapshot'],capture=acq['capture'],parent=row['source_run_id']))
    results.append(dict(query=params,total=response['total'],matches=matches))
history=[]
for term in ['典型颜色','颜色命名','物体颜色','资料与现实','常识色']:
    response=client.request('/history?'+urlencode({'q':term,'limit':20}))
    history.append(dict(q=term,total=response['total'],items=[{'id':r['id'],'title':r['title']} for r in response['items']]))
save(out,dict(time=datetime.now().astimezone().isoformat(timespec='seconds'),coverage='registered / indexed records only',
              runs=results,history=history))
print([(r['query'],r['total']) for r in results],[(r['q'],r['total']) for r in history])
