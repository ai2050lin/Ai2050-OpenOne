"""Persist the access policy itself and metadata-only duplicate checks for the next family."""
from datetime import datetime, timezone
from hashlib import sha256
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.robotparser import RobotFileParser
import sys
from club_shirt_catalogue import OUT, Client, save, read

URL='https://www.oldfootballshirts.com/robots.txt'
INDEX='https://www.oldfootballshirts.com/en/teams/'
ITEM='https://www.oldfootballshirts.com/en/teams/f/fiorentina/old-fiorentina-football-shirt-s67503.html'
NEXT='named-common-bean-dry-seed-coat-source-capacity.v1'

def check(token):
    assert read(OUT/'registration.json')['id']
    policy=OUT/'access-policy.json'
    if not policy.exists():
        # Discovery of the crawl policy only. Never request an excluded route.
        request=Request(URL,headers={'User-Agent':'ChatGPT-User'})
        with urlopen(request,timeout=20) as response:
            body=response.read(65536); status=response.status
        robot=RobotFileParser(URL);robot.parse(body.decode('utf8').splitlines())
        paths={u:robot.can_fetch('ChatGPT-User',u) for u in [INDEX,ITEM]}
        assert status==200 and not any(paths.values()),'Policy differs; review registered collection rules.'
        save(policy,dict(url=URL,observed=datetime.now(timezone.utc).isoformat(),sha256=sha256(body).hexdigest(),
             body=body.decode('utf8'),http=status,agent='ChatGPT-User',allowed=paths,team_pages_collected=0,
             photo_downloads=0,reason='Explicit group excludes /; no enumeration or alternative access to the restricted catalogue. Previously exposed indexed item is a lead only.'))
    c=Client(token_file=token); queries=[]
    for field,term in [('method',NEXT)]+[('q',s) for s in ['菜豆','种皮','dry bean','seed coat','Phaseolus','GRIN','无档案物名','品种']]:
        result=c.request('/runs?'+urlencode({field:term,'limit':100}))
        queries.append(dict(field=field,term=term,total=result['total'],items=[(r['id'],r['plan']['title']) for r in result['items']]))
    save(OUT/'next-family-lookup.json',dict(method=NEXT,queries=queries,proposed='具名普通菜豆成熟干籽粒种皮；品种中性名称，不以市场色类或种质编号作为第二真名。',status='metadata scoping only; a separate design must be registered before collection',
      source_leads=['https://npgsweb.ars-grin.gov/gringlobal/accessiondetail?id=1050302','https://genebanks.cgiar.org/resources/publications/key-access-and-utilization-descriptors-for-bean-genetic-resources/']))
    print('archive index not allowed; catalogue requests 0; next-family metadata matches',[(x['term'],x['total']) for x in queries],flush=True)

if __name__=='__main__':
    check(sys.argv[1])
