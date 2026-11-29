"""Sample 2018/19 clubs without consulting kit descriptions or model answers."""
from pathlib import Path
from urllib.request import Request, urlopen
from io import StringIO
from collections import Counter
import csv
import hashlib
import json
import re
import sys
import unicodedata
from datetime import date, datetime

from club_home_colour_history import OUT, ROOT, METHOD
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan

TITLE = '五个联赛的具名主场球衣能组成多少可核实的同类异色对'
WHY = '同赛季同联赛固定成年男子主场上衣，首次把两个比赛名录的俱乐部身份交叉核对，再查跨赛季主色和独立出处；赛事排名领骑衫不能替代俱乐部身份。'
LEAGUES = {'en':('E0',20),'de':('D1',18),'es':('SP1',20),'it':('I1',20),'fr':('F1',20)}
RULE = dict(season='2018/19 top level domestic league, all clubs, alphabetical identity order; compare 2017/18 or 2019/20 for stability. All five leagues frozen before inspecting colours. PL 2018/19 catalogue was previously exposed and counts only as discovery.',
 identity='Published names from openfootball and football-data.co.uk linked by same home/away role, score for and against, and fixture date. At least 12 exactly matching unique dated results, >4 times next rival and unique reciprocal best, require unique entire club mapping. Count spelling variants after Unicode case/accent/punctuation/whitespace normalization separately. Exact same names do not provide two aliases by themselves. Additional dated official names/neutral match-report aliases are allowed with explicit identity provenance. Exclude names with colour or pigment cue in the language used.',
 evidence='Document 2018/19 official club or league kit source for first-choice outfield shirt and its dominant torso colour; verify with editorially independent specimen, sporting archive or direct observation in a separately reported match using the named kit, retain provenance and licensing. A separately published reproduction of a club tweet is a single origin. Prefer explicit text; keep equal stripes and halves, goalkeepers, trim-only, away and unlabelled colours as ineligible or unresolved. Record an adjacent season supporting stability, not an extra club. Never infer colours from team names.',
 pairing='For n verified clubs and maximum single colour count m within each league, maximum disjoint unlike-colour pairs is min(floor(n/2), n-m); prove by pairing the two largest colour classes, ties alphabetical. Aggregate with no club reuse, disclose shared leagues and upstream catalogues. Report confirmed lower bound and unresolved upper bound. Original 24-pair gate. Only model study after 24 independent qualifying pairs; no generation here. Design is public material discovery, not a new lockbox.',
 sampling='Compare two complete fixture registries for all five leagues. Screen season-specific league catalogues and club primary descriptions alongside independent observer sources. Preserve unexamined as unresolved, do not extrapolate a partially reviewed league or convert a material audit into a biological or mechanistic claim.')
ENTRY=Path(__file__).resolve()


def read(p):
    return json.loads(p.read_text('utf8'))


def load_url(url):
    req=Request(url,headers={'User-Agent':'AI2050 academic material registry / 1.0'})
    with urlopen(req,timeout=45) as stream:
        b=stream.read(8_000_001)
        if len(b)>8_000_000:raise ValueError('Source exceeds bounded metadata size')
        return b


def fold(s):
    s=unicodedata.normalize('NFKD',s).casefold()
    return ''.join(c for c in s if c.isalnum())


def fixtures(data,source):
    if source=='openfootball':
        for r in json.loads(data)['matches']:
            ft=r.get('score',{}).get('ft')
            if ft:yield r['date'][:10],r['team1'],r['team2'],*ft
    else:
        for r in csv.DictReader(StringIO(data.decode('utf-8-sig',errors='replace'))):
            if not r.get('FTHG','').strip():continue
            d=r['Date'].strip()
            yield datetime.strptime(d,'%d/%m/%Y' if len(d)==10 else '%d/%m/%y').date().isoformat(),r['HomeTeam'],r['AwayTeam'],int(r['FTHG']),int(r['FTAG'])


def fingerprints(rows):
    result={}
    for d,a,b,x,y in rows:
        for club,mark in ((a,(d,'home',x,y)),(b,(d,'away',y,x))):
            result.setdefault(club,set()).add(mark)
    return result


def roster():
    checked_dir(OUT,48*2**20,operation=TITLE)
    seal={'leagues':LEAGUES,'rule':RULE,'budget_mib':48}
    if (OUT/'frame.json').exists():assert digest(read(OUT/'frame.json'))==digest(seal)
    else:save(OUT/'frame.json',seal)
    rows=[];manifest=[]
    for league,(key,expected) in LEAGUES.items():
        sheets=[]
        for source,url in [('openfootball',f'https://raw.githubusercontent.com/openfootball/football.json/master/2018-19/{league}.1.json'),
                           ('football-data',f'https://www.football-data.co.uk/mmz4281/1819/{key}.csv')]:
            raw=load_url(url); matches=list(fixtures(raw,source)); marks=fingerprints(matches)
            assert len(marks)==expected,(source,league,len(marks))
            sheets.append(marks);manifest.append(dict(league=league,source=source,url=url,sha256=hashlib.sha256(raw).hexdigest(),fixtures=len(matches)))
        left,right=sheets
        overlap=lambda a,b:len(left[a]&right[b])
        used=set()
        for name in sorted(left):
            ranked=sorted(right,key=lambda b:(-overlap(name,b),b))
            alias=ranked[0];n=overlap(name,alias);second=overlap(name,ranked[1])
            rev=max(overlap(k,alias) for k in left if k!=name)
            valid=n>=12 and n>4*max(second,rev) and alias not in used
            assert valid,(name,alias,n,second,rev)
            used.add(alias)
            rows.append(dict(case_id=league+'/'+name,league=league,noun=name,alias=alias,match=n,next=second,reverse=rev,distinct=fold(name)!=fold(alias)))
        print(league,len(used), 'fixture identities matched',flush=True)
    save(OUT/'fixture-sources.json',manifest)
    write_rows('questions.jsonl',rows)


def write_rows(name,rows):
    (OUT/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8')


def get_rows(name):
    return [json.loads(s) for s in (OUT/name).read_text('utf8').splitlines()]


def freeze(token):
    h=read(OUT/'history.json')
    assert h['queries'][0]['total']==0 and len(get_rows('questions.jsonl'))==98
    old=read(OUT.parent/'flower_three_colour_capacity_v1/protocol.json')
    code=file_sha(ENTRY); identity=file_sha(OUT/'questions.jsonl')
    p=old|dict(title=TITLE,objective=WHY,hypothesis='独立记录的主场球衣可提供至少24对相同联赛、不同稳定主色和双真名的俱乐部。',alternatives='来源相依、双色、只见一个名称、换季或同俱乐部重复，令合格物对数量不足；仍未核对的物件保留未知。',principle=RULE['identity']+RULE['evidence'],criteria=RULE['pairing'],family_ids=['within-league-club-identity','season-specific-shirt'],entrypoint_sha256=code,
        dataset=dict(id=METHOD,revision='1',content_sha256=identity,case_count=98,split_manifest_sha256=file_sha(OUT/'frame.json'),exposure=RULE['season']),
        acquisition=old['acquisition']|dict(model_id='External dated football club and shirt catalogues (CPU)',model_snapshot=digest(read(OUT/'fixture-sources.json')),inputs_sha256=identity,code_sha256=code,seed=3242,capture=dict(layers=['external only'],readouts=['shirt body','fixture identity'],boundary='dated source metadata and physical kit descriptions, no Qwen forward'),precision='recorded names, colours, exact fixture overlap; no model values'),
        analysis=old['analysis']|dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(RULE),selection=RULE,required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(p);save(OUT/'protocol.json',p)
    client=Client(token_file=token);pf=client.preflight(p);save(OUT/'preflight.json',pf)
    assert not any('same_analysis_key' in m['reasons'] for m in pf['matches'])
    reg=client.start(pf,'club-shirt-'+digest(p)[:18],'new_acquisition',WHY)
    save(OUT/'registration.json',reg)
    (OUT/'test.py').write_bytes(ENTRY.read_bytes())
    print(reg['id'],flush=True)


if __name__=='__main__':
    if sys.argv[1]=='roster':roster()
    elif sys.argv[1]=='freeze':freeze(sys.argv[2])
