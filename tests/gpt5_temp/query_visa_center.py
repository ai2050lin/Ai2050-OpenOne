import sys,json
from pathlib import Path
sys.path.insert(0,str(Path('.').resolve()))
from deploy.test_archive_client import Client,save
D=Path('tests/gpt5/result/color_source_audit_v1')
try:
 c=Client(token_file=Path(r'D:\AI2050\ai2050-center-auth\admin_token'))
 out={}
 for field,term in [('method','visa-concept-color-attribute-new-family.v1'),('q','VisA visual attributes concept color'),('q','new family no-report Qwen color')]:
  j=c.request('/runs?'+field+'='+term.replace(' ','%20')+'&limit=60')
  out[term]=dict(total=j.get('total'),runs=[dict(id=x.get('id'),title=x.get('plan',{}).get('title'),state=x.get('state')) for x in j.get('items',[])])
 out['state']='query_succeeded'
except Exception as e:
 out={'state':'connection_failed','error':type(e).__name__,'details':str(e)}
save(D/'centre-dedup.json',out)
print(json.dumps(out,ensure_ascii=False))
