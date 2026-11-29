"""Audit the registered club panel using dated shirt records and independent specimens."""
from collections import Counter, defaultdict
from pathlib import Path
import re

from club_shirt_material import OUT, TITLE, LEAGUES, get_rows, write_rows, read, save, fold
from fresh_identity_view import render
from shared.dist_protocol.test_archive import file_sha


def fields():
    target = OUT/'handbook-fields.json'
    if not (OUT/'review-cache/en18_publisher.json').exists():
        return read(target)
    books = {}
    for source in ('en17','en18_publisher','en19'):
        book = {}
        for page in read(OUT/'review-cache'/(source+'.json')):
            words = page['words']
            club = ' '.join(w['text'] for w in words if abs(w['top']-words[0]['top'])<3)
            home = next(w for w in words if w['text'].lower()=='home')
            first = next(w for w in words if w['text'].lower().startswith('shirt') and
                         w['top']>home['top'] and w['x0']<154)
            block = ' '.join(w['text'] for w in words if 35<w['x0']<153 and
                             first['top']-2<w['top']<first['top']+50)
            shirt = re.split(r'Shirts?\s*:',block,flags=re.I)[1]
            shirt = re.split(r'/|Shorts\s*:|Socks\s*:',shirt,flags=re.I)[0].strip(' ,.')
            book[club] = dict(page=page['page'],shirt=shirt)
        assert len(book)==20
        books[source]=book
    mirror={r['page']:r for r in read(OUT/'en18-field.json')['records']}
    differences=[]
    for row in books['en18_publisher'].values():
        other=mirror[row['page']]['shirt']
        if fold(row['shirt'])!=fold(other):
            differences.append([row['page'],row['shirt'],other])
    save(target,dict(books=books,mirror_differences=differences))
    return read(target)


def colour(label):
    # An explicit basic-colour body, optionally with a qualified panel or trim.
    base=re.split(r'\s+with\s+',label,flags=re.I)[0].strip().lower()
    for name in ('red','blue','white','black','green','yellow','purple'):
        if base==name or base in ('field blue','bold blue','sky blue','light blue','dark blue',
                                    'gym red','sport red','university red','action red') and base.endswith(name):
            return name


def evidence(kind, url, detail, hue=None, season='2018/19'):
    return dict(kind=kind,url=url,note=detail,hue=hue,season=season)


def extra_facts(urls):
    result=defaultdict(list)
    def add(club,*args):
        result[club].append(evidence(*args))
    for club,name,uri,note in [
        ('en/Liverpool FC','red','https://classic11.com/products/2018-19-liverpool-home-football-shirt-xl','评级 9/10 的成人二手主场上衣，红底白边'),
        ('en/Manchester United','red','https://classic11.com/products/2018-19-man-utd-home-football-shirt-l','评级 9/10 的成人原件，红色，黑色饰边'),
        ('en/Tottenham Hotspur','white','https://thesoccerarchive.com/collections/premier-league/products/tottenham-2018-19-vaporknit-home-shirt-kane-10-2xl','带 Kane 10 印号的 2XL 主场实物，商户标为白色'),
        ('en/Manchester City','blue','https://thevault.co.uk/products/2018-19-manchester-city-home-shirt-excellent-s','S 号单件，背面抽丝有实拍说明，蓝身及藏蓝袖饰')]:
        add(club,'specimen',uri,note,name)
    for club,key,detail in [
        ('en/Everton FC','everton-home-football-shirt-m','蓝色白边，单品 32377，网页另标 Football Aid，比赛版本待核'),
        ('en/Arsenal FC','arsenal-home-football-shirt-l','单件为红色白边，手册列红和白，需要当季主次部位证据'),
        ('en/Newcastle United','newcastle-united-home-football-shirt-s','单件与手册均为黑白条纹，无法取一个主色'),
        ('es/Real Madrid','real-madrid-home-football-shirt-s','单件标签为香草色、黑边，独立媒体按白色描述，粒度有分歧')]:
        add(club,'specimen_scope','https://classic11.com/products/2018-19-'+key,detail)
    add('en/Everton FC','specimen_scope','https://www.classicfootballshirts.com/2018-19-everton-home-shirt-910-s-eveh18159bs.html','普通 S 号主场单件有品相记录，本次没有核定该件的躯干颜色')
    for club,code,url,detail,year,hue in [
        ('de/FC Schalke 04','primary','https://schalke04.de/inside/schalke-und-umbro-stellen-koenigsblaues-heimtrikot-vor/','俱乐部当季常规主场为宝蓝色','2018/19','blue'),
        ('fr/FC Nantes','primary','https://www.fcnantes.com/articles/article2809.php?num=24259','正常主场黄色同色条纹、绿色领口','2018/19','yellow'),
        ('fr/FC Nantes','adjacent','https://www.fcnantes.com/articles/article2809.php?num=18891','黄色占主，绿色袖口','2017/18','yellow'),
        ('es/Villarreal CF','primary','https://villarrealcf.es/es/una-equipacio-un-sentiment/','俱乐部与厂商当季主场黄色','2018/19','yellow'),
        ('es/Villarreal CF','same_origin','https://www.footballshirtculture.com/18-19-kits/villarreal-2018-2019-joma-home-kit.html','重复俱乐部和 Joma 的发布来源','2018/19','yellow'),
        ('it/ACF Fiorentina','adjacent','https://www.nss-sports.com/it/kits/19209/fiorentina-2019-2020-maglia','次季主场紫色','2019/20','purple'),
        ('it/Parma Calcio 1913','role_conflict',urls['it_review']['url'],'专业刊物主场列为十字款，与联赛第一栏称黑色产生款式归属歧义','2018/19',None)]:
        add(club,code,url,detail,hue,year)
    italy={
        'Atalanta':('黑蓝条纹',None),'Bologna FC':('红蓝条纹',None),'Cagliari Calcio':('红蓝',None),
        'Chievo Verona':('黄','yellow'),'Empoli FC':('浅蓝至深蓝','blue'),'ACF Fiorentina':('紫','purple'),
        'Frosinone Calcio':('黄，宝蓝细节','yellow'),'Genoa CFC':('红蓝拼色',None),'Inter':('黑蓝',None),
        'Juventus':('白黑',None),'Lazio Roma':('天蓝和白',None),'AC Milan':('红黑',None),
        'SSC Napoli':('天蓝','blue'),'Parma Calcio 1913':('第一栏黑，另列白底黑十字',None),
        'AS Roma':('队红','red'),'Sampdoria':('蓝底，胸部多色横带','blue'),'Sassuolo Calcio':('黑绿条纹',None),
        'SPAL 2013 Ferrara':('白天蓝纵纹',None),'Torino FC':('深榴红，基本色未定',None),
        'Udinese Calcio':('黑白纵纹',None)}
    for club,(detail,hue) in italy.items():
        add('it/'+club,'registered_first',urls['it18']['url'],detail+'。联赛登记第 1 页，索引可读，PDF 原字节未取回。',hue)
    return result


def match_pairs(clubs):
    buckets=defaultdict(list)
    for row in clubs:
        buckets[row['hue']].append(row['case_id'])
    groups=sorted((sorted(v) for v in buckets.values()),key=lambda a:(-len(a),a))
    pairs=[]
    while len(groups)>=2:
        pairs.append([groups[0].pop(0),groups[1].pop(0)])
        groups=sorted((v for v in groups if v),key=lambda a:(-len(a),a))
    return pairs


def main():
    raw=fields()
    urls=read(OUT/'kit-sources.json')
    books=raw['books']
    extra=extra_facts(urls)
    save(OUT/'extra-kit-facts.json',extra)
    originals=get_rows('questions.jsonl')
    indexes=[read(OUT/name)['clubs'] for name in ('specimen-index.json','collection-index.json')]
    rows=[]
    for r in originals:
        cid=r['case_id']
        ev=list(extra.get(cid,[]))
        if r['league']=='en':
            home=next(k for k in books['en18_publisher'] if k==r['noun'] or k==r['alias'] or r['noun']==k+' FC')
            for src,year in [('en18_publisher','2018/19'),('en17','2017/18'),('en19','2019/20')]:
                if home in books[src]:
                    field=books[src][home]
                    ev.append(evidence('primary' if src=='en18_publisher' else 'adjacent',urls[src]['url'],
                                f"第 {field['page']} 页，主场上衣 {field['shirt']}",colour(field['shirt']),year))
        primary=next((e for e in ev if e['kind'] in ('primary','registered_first')),None)
        hue=primary and primary['hue']
        missing=[]
        if not r['distinct']:missing.append('两份名录写法相同，缺第二个中性名称')
        if 'bordeaux' in cid.casefold():missing.append('名称带色名线索')
        if not primary:missing.append('缺本赛季常规第一上衣的已核一手记录')
        if primary and not hue:missing.append('上衣颜色多值或具体色名缺单一基本色')
        if not any(e['kind']=='specimen' and e['hue']==hue for e in ev):missing.append('缺独立、同版且主色明确的第二份证据')
        if not hue or not any(e['kind']=='adjacent' and e['hue']==hue for e in ev):missing.append('缺相邻赛季同主色核对')
        if any(e['kind']=='role_conflict' for e in ev):missing.append('第一套与实际普通主场款式冲突')
        catalog=[m[cid]['2018-19'] for m in indexes]
        rows.append(r|dict(hue=hue,eligible=not missing,missing=missing,evidence=ev,catalogue_hits=catalog,
                       model_measured=False,model_answer=None,native=None,question=f"In the 2018/19 domestic league season, what was the main body colour of the men's first-choice home outfield shirt worn by {r['noun']}?"))
    assert set(extra)<=set(r['case_id'] for r in rows)
    write_rows('case_results.jsonl',rows)
    pairs={}
    summary={}
    for league in LEAGUES:
        part=[r for r in rows if r['league']==league]
        verified=[r for r in part if r['eligible']]
        n=len(verified)
        maxcol=max(Counter(r['hue'] for r in verified).values(),default=0)
        pairs[league]=match_pairs(verified)
        assert len(pairs[league])==min(n//2,n-maxcol)
        summary[league]=dict(clubs=len(part),aliases=sum(r['distinct'] for r in part),primary=sum(any(e['kind'] in ('primary','registered_first') for e in r['evidence']) for r in part),
                             eligible=n,pairs=len(pairs[league]),indexed=sum(any(r['catalogue_hits']) for r in part))
    total=sum(len(v) for v in pairs.values())
    maximum=sum(v['clubs']//2 for v in summary.values())
    linked=sum(v['indexed']//2 for v in summary.values())
    save(OUT/'pairs.json',pairs)
    c=dict(leagues=summary,confirmed_pairs=total,threshold=24,gate=total>=24,unrestricted_upper=maximum,catalogue_upper=linked,
           no_model_run=True,scope='complete frozen roster; incomplete independent colour provenance; indexed ceiling applies only to the two fixed URL matching methods')
    save(OUT/'conclusion.json',c)
    validate(rows,pairs,c,raw)
    view=[]
    for r in rows:
        evidence_text='；'.join(f"{e['season']} {e['note']} {e['url']}" for e in r['evidence'])
        status='、'.join(r['missing']) or '实物资料已通过'
        view.append(dict(id=r['case_id'],name=r['noun'],aliases=[r['noun'],r['alias']],points=[
             [r['match'],max(r['reverse'],r['next']),len(r['evidence']),r['case_id']+' · '+status]],
             text=r['alias']+' · '+r['question']+' '+status+'。'+evidence_text+'。Qwen 原答、token、神经元原值均无，本轮为外部资料核对。'))
    render(OUT,view,TITLE,['两名录的同场吻合数','次优竞争身份的吻合数','已核对资料条数（含冲突）'])
    save(OUT/'lookup.json',[r|dict(measured=False) for r in read(OUT/'lookup.json')])
    print(summary,'strict pairs',total,'linked-only upper',linked,'roster upper',maximum,flush=True)


def validate(rows,pairs,c,raw):
    assert len(rows)==len(set(x['case_id'] for x in rows))==98 and len(raw['books'])==3
    panel={r['case_id']:r for r in rows}
    used=set()
    for league,items in pairs.items():
        for a,b in items:
            assert not {a,b}&used and a!=b
            used.update((a,b))
            assert panel[a]['league']==panel[b]['league']==league and panel[a]['hue']!=panel[b]['hue']
            for i in (a,b):
                r=panel[i]
                assert r['eligible'] and not r['missing'] and r['distinct'] and r['match']>=12
                assert r['match']>4*max(r['next'],r['reverse'])
                sources=[e for e in r['evidence'] if e['hue']==r['hue']]
                assert {'primary','specimen','adjacent'}<={e['kind'] for e in sources}
                assert len({e['url'].split('/')[2] for e in sources})>=2
    assert all(r['model_measured'] is False and r['native'] is None for r in rows)
    save(OUT/'validation.json',dict(club_ids=len(rows),paired_distinct=len(used),registered_gate=24,
        supplied_model_values=0,handbook_rows=sum(map(len,raw['books'].values())),mirror_differences=raw['mirror_differences'],
        pairing_optimum_verified=True,case_sha256=file_sha(OUT/'case_results.jsonl'),pairs_sha256=file_sha(OUT/'pairs.json')))


if __name__=='__main__':
    main()
