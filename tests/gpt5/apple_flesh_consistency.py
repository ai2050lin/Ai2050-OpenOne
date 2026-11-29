"""Reconcile all linked USDA descriptor codes, including mixed and cream observations."""
from collections import defaultdict,Counter
from apple_flesh_tables import page,clean
from apple_flesh_fetch import D,TMP,read,save,fetch
from apple_flesh_join import HUES
import sys,re,time
def label(code):
    base = ('us-code-'+code[0]) if code in [k+'+'+k for k in HUES] else 'us-other-'+code.replace('+','-')
    return base + '-retry' if (TMP/(base+'-retry.bin')).is_file() else base
def acquire():
    cb=read(D/'us-codebook.json');t0=time.monotonic()
    for n,(code,v) in enumerate(cb.items(),1):
        k=label(code)
        if not (TMP/(k+'.bin')).is_file():fetch(k,v['url'])
        if n%4==0:print('all observed USDA classes',n,'/',len(cb),'elapsed',round(time.monotonic()-t0),'seconds, remaining approx',11*(len(cb)-n),flush=True)
def reconcile():
    cb=read(D/'us-codebook.json'); base=read(D/'us-accessions.json')
    cover={};allcodes=defaultdict(set);integrity={}
    for code,v in cb.items():
        k=label(code);f=TMP/(k+'.bin')
        if not f.exists():
            cover[code]=dict(expected=v['count'],complete=False);continue
        p=page(k);rs=p.xpath("//table[@id='searchtable']//tr[td/a[contains(@href,'accessiondetail')]]")
        ids=set()
        for tr in rs:
            c=[clean(x) for x in tr.xpath('td')]
            assert len(c)==9 and c[7]==code
            ids.add(c[1]);allcodes[c[1]].add(code)
        cover[code]=dict(expected=v['count'],rows=len(rs),accessions=len(ids),complete=len(ids)==v['count'])
    save(D/'all-code-coverage.json',cover)
    for i,r in base.items():
        integrity[i]=dict(codes=sorted(allcodes[i]),single_observed_code=len(allcodes[i])==1,
            count_in_records=len(allcodes[i]),coverage_complete=all(v['complete'] for v in cover.values()))
    save(D/'us-stability.json',integrity)
    reduced=[i for i,r in base.items() if r['domestic'] and len(integrity[i]['codes'])==1]
    print('completed',sum(v['complete'] for v in cover.values()),'/',len(cover),'unique domestic accessions with only one recorded frozen code',len(reduced),flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:acquire()
    reconcile()
