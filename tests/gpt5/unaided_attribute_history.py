"""Register the origin of object identities and search for attribute-request crossover tests."""
import sys
from urllib.parse import urlencode
from unaided_colour_history import D as PARENT,Client,checked_dir,file_sha,read,save

D=PARENT.parent/'unaided_colour_shape_request_v1'
METHOD='unaided-object-specific-colour-vs-shape-request.v1'
WHY='同物同位置只换颜色或形状请求，用同词类异色物对的三重差分离一般报色倾向与对象特异的颜色唤起。'

def history(token):
    checked_dir(D,3*2**30,operation='无档案等长属性请求测试查重')
    c=Client(token_file=token);results=[]
    for key,value in [('method',METHOD),('q','形状'),('q','属性请求'),('q','典型色'),('q','CoDa')]:
        data=c.request('/runs?'+urlencode({key:value,'limit':25}))
        results.append(dict(term=value,total=data['total'],matches=[dict(id=x['id'],title=x['plan']['title']) for x in data['items']]))
    rid=read(PARENT/'registration.json')['id']
    ack=c.request('/runs/'+rid+'/receipt?verify=true')
    assert ack['readback_verified'] and not ack['missing_core_roles']
    artifacts={x['name']:x['sha256'] for x in ack['artifacts']}
    reuse=['protocol.json','questions.jsonl','history.json']
    assert all(file_sha(PARENT/n)==artifacts[n] for n in reuse)
    save(D/'history.json',dict(queries=results,parent=rid,receipt=ack['receipt_sha256'],files={n:artifacts[n] for n in reuse},new_validation=WHY))
    assert results[0]['total']==0
    print([(x['term'],x['total']) for x in results],flush=True)

if __name__=='__main__':history(sys.argv[1])
