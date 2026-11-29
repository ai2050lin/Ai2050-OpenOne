"""Follow the published UK's GET pagination and read its public cultivar name index."""
import re,time
from urllib.parse import urlencode,urljoin,parse_qs,urlsplit
from apple_flesh_tables import page,clean
from apple_flesh_fetch import D,TMP,UK,fetch,read,save

def members(p):
    res=[]
    for a in p.xpath("//p/a[contains(@href,'full2.php')]"):
        parent=a.getparent(); names=parent.xpath("./span[@class='lead']")
        if not names:continue
        q=parse_qs(urlsplit(a.get('href')).query)
        res.append(dict(name=clean(names[0]),url=urljoin(UK,a.get('href')),acc=q.get('acc4',[None])[0],variety=q.get('id',q.get('varid',[None]))[0]))
    return res
def next_page(root,current):
    for form in root.xpath('//form'):
        if 'Next Matches' not in clean(form):continue
        fields=[(e.get('name'),e.get('value','')) for e in form.xpath('.//input[@name]')]
        return urljoin(current,form.get('action'))+'?'+urlencode(fields)
    return None
def run():
    start=time.monotonic()
    fetch('uk-index-all',urljoin(UK,page('uk-az').xpath('//form/@action')[0]),urlencode(dict(az='all',fruit='Apple')).encode(),limit=9*2**20)
    allrows={}; meta={}
    for hue in read(D/'uk-options.json')['choices']:
        base='uk-list-'+hue.lower();k=base;vis=set();rs=[];expected=None
        while True:
            doc=page(k)
            if expected is None:
                m=re.search(r'([\d,]+)\s+matches',clean(doc),re.I);assert m
                expected=int(m[1].replace(',',''))
            batch=members(doc);rs.extend(batch);vis.add(k)
            url=next_page(doc,UK)
            if not url or not batch:break
            u=parse_qs(urlsplit(url).query);offset=int(u['startresult'][0]);k=base+'-'+str(offset)
            if k in vis:break
            response=fetch(k,url)
            if not response.get('sha'):break
            if len(vis)%5==0:
                print(hue,len(rs),'/',expected,'elapsed',round(time.monotonic()-start),'seconds, remaining this shade approx',round((expected-len(rs))*((time.monotonic()-start)/max(1,len(rs)))),flush=True)
            time.sleep(.35)
        allrows[hue]=rs
        meta[hue]=dict(expected=expected,read=len(rs),distinct=len({(r['acc'],r['variety']) for r in rs}),pages=len(vis),
                    complete=len(rs)==expected)
        save(D/'uk-list-coverage.json',meta)
        save(D/'uk-list.json',allrows)
        print('finished',hue,meta[hue],flush=True)
if __name__=='__main__':run()
