import sys,json,io
sys.path.insert(0,r'D:\AI2050\Ai2050-OpenOne\tests\gpt5')
sys.path.insert(0,r'D:\AI2050\Ai2050-OpenOne\tests\glm5')
import unaided_colour_layer_sparsity as U
c=U.client()
out={}
for q in ({'method':U.METHOD},{'q':'逐层置零'},{'q':'答前位置'}):
    r=c.request('/runs?'+U.urlencode(q|{'limit':40})) if hasattr(U,'urlencode') else None
    out[str(q)]=dict(total=r['total'],items=[(k['id'],k.get('state'),k.get('archive_state')) for k in r['items']]) if r else 'no urlencode'
io.open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_centre_probe.txt','w',encoding='utf-8').write(json.dumps(out,ensure_ascii=False,indent=1))
