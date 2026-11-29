"""Read archive metadata for the home-shirt identity question before sourcing examples."""
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save


METHOD = 'unaided-club-home-shirt-identity.v1'
OUT = ROOT/'tests/gpt5/result/club_home_shirt_identity_v1'
TERMS = ('俱乐部', '足球', '主场球衣', '球衣主色', '领骑衫', 'home kit', 'home shirt',
         'club colours', 'club colors', 'football club', 'shirt', 'team identity', '俱乐部简称')
PRIOR = ('jersey_colour_v1', 'jersey_country_v1', 'dual_name_identity_colour_v1')


def history(token_file):
    import json
    checked_dir(OUT, 2**20, operation='查重无色提示的俱乐部主场上衣')
    client = Client(token_file=token_file)
    queries = []
    for field, term in [('method', METHOD), *(('q', t) for t in TERMS)]:
        offset = 0
        matches = []
        while True:
            results = client.request('/runs?' + urlencode({field:term, 'limit':100, 'offset':offset}))
            hits = results['items']
            matches.extend({'id':r['id'], 'title':r['plan']['title']} for r in hits)
            offset += len(hits)
            if offset >= results['total'] or not hits:
                break
            if len({r['id'] for r in matches}) != len(matches):
                break
        queries.append(dict(field=field, term=term, total=results['total'], matches=matches))
    parents = {}
    for dataset in PRIOR:
        f = OUT.parent/dataset/'closeout.json'
        if not f.is_file():
            parents[dataset] = {'missing':'本地缺该研究的技术收尾回执'}
            continue
        previous = json.loads(f.read_text('utf8'))
        receipt = client.request('/runs/'+previous['run']+'/receipt?verify=true')
        assert receipt['readback_verified'] and previous['receipt']==receipt['receipt_sha256']
        parents[dataset] = {'run':previous['run'], 'receipt':previous['receipt']}
    save(OUT/'history.json', {'method':METHOD, 'utc':datetime.now(timezone.utc).isoformat(),
         'queries':queries,'parents':parents,'scope':'中心检索返回的运行元数据。未打开题目、原场或锁箱。正式 preflight 在材料方案冻结后执行。'})
    print([(q['term'],q['total']) for q in queries],flush=True)


if __name__=='__main__':
    history(sys.argv[1])
