"""Read paired, publicly downloadable CGN fruit-colour observations with original cell IDs."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.parse import urljoin,urlsplit
from urllib.request import urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile
from produce_state_sources import OUT,ROOT
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import file_sha

BASE='https://cgn.websites.wur.nl/Website/downloads/'

def download():
    checked_dir(OUT,64*2**20,operation='CGN 果皮两期颜色的来源数据')
    assert (OUT/'history.json').is_file()
    catalog={}
    for crop,idx in [('pepper',38),('tomato',37),('eggplant',39)]:
        page=urljoin(BASE,f'DownloadCnr{idx}.htm')
        with urlopen(page,timeout=45) as f:body=f.read()
        text=body.decode('latin1')
        links=[(name.strip(),urljoin(page,url)) for url,name in re.findall(r'<a[^>]*href\s*=\s*["\']([^"\']+)["\'][^>]*>(.*?)</a>',text,re.I|re.S)]
        cols={}
        for key,label in [('early','immature fruit color'),('late','mature fruit color'),('passport','passport data')]:
            url=next((u for n,u in links if re.sub('<[^>]*>','',n).strip().lower()==label),None)
            if not url:continue
            assert urlsplit(url).hostname=='cgn.websites.wur.nl'
            path=OUT/Path(urlsplit(url).path).name
            if not path.exists():
                with urlopen(url,timeout=60) as f:raw=f.read(24*2**20)
                assert len(raw)<24*2**20
                path.with_suffix('.partial').write_bytes(raw);path.with_suffix('.partial').replace(path)
            cols[key]=dict(url=url,file=path.name,sha256=file_sha(path))
        catalog[crop]=dict(page=page,page_sha=hashlib.sha256(body).hexdigest(),files=cols,
                           missing=sorted({'early','late','passport'}-set(cols)))
    save(OUT/'cgn-sources.json',catalog)
    print({c:list(k['files']) for c,k in catalog.items()})


def sheets(path):
    with ZipFile(path) as z:
        strings=[''.join(t.text or '' for t in x.iterfind('.//{*}t')) for x in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        files=ET.fromstring(z.read('xl/workbook.xml')).findall('.//{*}sheet')
        data={}
        for i,s in enumerate(files,1):
            rows=[]
            for row in ET.fromstring(z.read(f'xl/worksheets/sheet{i}.xml')).findall('.//{*}row'):
                r={}
                for c in row.findall('{*}c'):
                    v=c.findtext('{*}v')
                    if v is None:continue
                    if c.get('t')=='s':v=strings[int(v)]
                    r[re.match('[A-Z]+',c.attrib['r'])[0]]=v.strip()
                rows.append((row.get('r'),r))
            data[s.attrib['name'].casefold()]=rows
        return data

def inspect():
    for crop,meta in json.loads((OUT/'cgn-sources.json').read_bytes()).items():
        for name,f in meta['files'].items():
            book=sheets(OUT/f['file'])
            print(crop,name,list(book),flush=True)
            if name=='passport':
                for label,v in book.items():
                    if label not in ('read me','readme'):print(label,[(n,list(a.items())[:17]) for n,a in v[:2]],flush=True)
            else:print(book['methods'],flush=True)

# Accept only a single supported basic colour. Unmapped, mixed and ambiguous
# observations keep their original cell and score, including 0, '+', and '99'.
def scale(pairs):
    return {code:colour for colour,codes in pairs.items() for code in codes.split()}

SCALES={
    'M-0476':scale({'green':'B','white':'C','purple':'A 1 2 3 4 5 6 7 8 9'}),
    'M-0541':scale({'purple':'A','green':'B','white':'C'}),
    'M-0654':scale({'green':'1','white':'2','yellow':'3','red':'4 5','purple':'7','black':'9'}),
    'M-0884':scale({'white':'1','yellow':'2','green':'3','red':'4','purple':'6','black':'8'}),
    'M-0543':scale({'yellow':'A','red':'B','brown':'C','orange':'D','purple':'E','gray':'F','green':'G'}),
    'M-0528':scale({'green':'1 2 3 4 5 6 7 8 9','yellow':'B F','orange':'C','purple':'D'}),
    'M-0877':scale({'white':'1','yellow':'2','green':'3','orange':'4','purple':'5 6'}),
    'M-0529':scale({'red':'A B','orange':'C J','yellow':'E F','green':'G','brown':'I','white':'K'}),
    'M-0878':scale({'white':'1','yellow':'2','orange':'5 6','red':'7 8 9','purple':'10','brown':'11','black':'12'}),
    'M-0506':scale({'green':'1 2 3 4 5 6 7 8 9'}),
    'M-0505':scale({'red':'A','orange':'B','pink':'C','yellow':'D','green':'G','brown':'H','white':'I','purple':'P'}),
    'M-0793':scale({'green':'1','yellow':'2','orange':'3','pink':'4','red':'5'}),
}

def observations(book):
    descriptions={r['A']:r.get('C','') for _,r in book['methods'][1:]}
    experiments={r['A']:dict(year=r.get('B'),description=r.get('C','')) for _,r in book['experiments'][1:]}
    d=book['data'];methods=d[0][1];exps=d[1][1];values={}
    assert set(methods.values()) <= set(SCALES)
    for row,r in d[2:]:
        accession=r['A']
        for col,raw in r.items():
            if col=='A' or not raw:continue
            m=methods[col];ex=exps[col]
            assert ex in experiments and m in descriptions and (accession,ex) not in values
            values[accession,ex]=dict(method=m,raw=raw,colour=SCALES[m].get(raw.upper()),cell=col+row)
    return values,descriptions,experiments

def material():
    import gzip
    catalog=json.loads((OUT/'cgn-sources.json').read_bytes());allrefs=[];counts={};methods={};exp={}
    with gzip.open(OUT/'paired-source-cells.jsonl.gz','wt',encoding='utf8') as f:
        for crop,meta in catalog.items():
            assert not meta['missing']
            books={}
            for label,info in meta['files'].items():
                p=OUT/info['file'];assert file_sha(p)==info['sha256'];books[label]=sheets(p)
            p=books['passport']['data'];head=p[0][1];assert [head[k] for k in 'BEFH']==['ACCENUMB','GENUS','SPECIES','ACCNAME']
            names={r['B']:dict(id=r['B'],name=r.get('H',''),genus=r.get('E',''),species=r.get('F',''),crop=crop) for _,r in p[1:] if r.get('B')}
            early,d1,e1=observations(books['early']);late,d2,e2=observations(books['late']);accs=defaultdict(list)
            methods.update(d1|d2);exp[crop]=e1|e2
            exact=0
            for key in sorted(early.keys()|late.keys()):
                accession,experiment=key;x=early.get(key);y=late.get(key)
                f.write(json.dumps(dict(id=accession,crop=crop,experiment=experiment,early=x,late=y))+'\n')
                accs[accession].append((experiment,x,y))
                exact+=bool(x and y)
            total=Counter()
            for accession,rs in accs.items():
                full=[(ex,x['colour'],y['colour']) for ex,x,y in rs if x and y and x['colour'] and y['colour']]
                pairs={(a,b) for _,a,b in full}
                # Single-stage observations can contradict the paired trials.
                stages=[{r[j]['colour'] for r in rs if r[j] and r[j]['colour']} for j in (1,2)]
                unknown=any(v and v['colour'] is None for _,x,y in rs for v in (x,y))
                if not full:status='no usable same-trial pair'
                elif len(pairs)>1 or any(len(x)>1 for x in stages):status='disagreement across trials'
                elif unknown:status='additional ambiguous score'
                elif accession not in names:status='missing current passport'
                else:status='consistent'
                total[status]+=1
                obj=names.get(accession,dict(id=accession,name='',genus='',species='',crop=crop))
                allrefs.append(obj|dict(status=status,paired_trials=full,colors=next(iter(pairs)) if status=='consistent' else None))
            counts[crop]=dict(early_cells=len(early),late_cells=len(late),paired_cells=exact,accessions=len(accs),statuses=total)
    with (OUT/'accessions.jsonl').open('w',encoding='utf8') as f:
        for r in allrefs:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    # Retain experiment IDs and years; full descriptive texts stay in the named original worksheets.
    save(OUT/'source-summary.json',dict(crops=counts,methods=methods,years={c:{e:v['year'] for e,v in d.items()} for c,d in exp.items()},
         limits='Same CGN accession and experiment. Individual fruit identity and illumination were not recorded. For eggplant, normal market harvest precedes botanical maturity.'))
    for c,k in counts.items():
        good=[x for x in allrefs if x['crop']==c and x['colors']]
        print(c,k,'transitions:',Counter(tuple(x['colors']) for x in good).most_common(16),flush=True)

if __name__=='__main__':{'download':download,'inspect':inspect,'material':material}[sys.argv[1]]()
