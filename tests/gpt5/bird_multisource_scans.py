"""Index the source rows, physical identities, and visible spectrum fingerprints."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
from bird_multisource_inventory import D, ENTRY, file_sha, local, read, save
from bird_spectrum_rows import rows, sheets, strings
from bird_workbook_schema import workbooks

WAVES=list(range(400,701,2))
HEADER=('book','sheet','row','source','jetz','original','patch','sex','museum','catalog','voucher','individual','id','spectrum','min','max','angle','instrument')
def text(value):
    return ' '.join(str(value).strip().split())
def name(value):
    return text(value.replace('_',' ')).casefold()
def make_voucher(museum,catalog,combined,individual):
    # The database supplies a combined institution / catalogue field for most vouchers.
    # Keep periods and other internal catalogue separators; drop only the prefix boundary.
    def norm(s):return text(s).upper()
    combined,museum,catalog,individual=map(norm,(combined,museum,catalog,individual))
    choices=set()
    if combined:
        m=re.fullmatch(r'([A-Z]{2,12})[ _-]+([A-Z\d][A-Z\d./ -]*)',combined)
        if m:choices.add((m[1],m[2]))
    if re.fullmatch(r'[A-Z]{2,12}',museum) and catalog:
        prefix=re.match(r'^'+museum+r'[ _-]*',catalog)
        choices.add((museum,catalog[prefix.end():] if prefix else catalog))
    if not choices and re.fullmatch(r'MNHN[-A-Z0-9]+',individual):
        choices.add(('MNHN',individual[4:].lstrip('-')))
    valid={p+':'+s for p,s in choices if re.fullmatch(r'[A-Z\d][A-Z\d./ -]{0,45}',s) and re.search(r'\d',s)
           and not re.search(r'ASSIGN|UNKNOWN|NOT |NONE|PENDING|MISSING',s) and not re.fullmatch('0+',s)}
    return next(iter(valid)) if len(valid)==1 else ''

def scan(f):
    p=local(f)
    assert file_sha(p)==f['sha256']
    out=D/'shards'/(p.stem+'.jsonl.gz')
    meta=D/'shards'/(p.stem+'.json')
    if out.exists() and meta.exists():
        m=read(meta)
        if m['code']==file_sha(Path(__file__)) and m['digest']==file_sha(out):return m
    tmp=out.with_suffix('.partial');t=time.monotonic();count=Counter();low=None;high=None
    with gzip.open(tmp,'wt',encoding='utf8',compresslevel=3) as dest:
        for book,z in workbooks(p):
            ss=strings(z)
            for sheet,part in sheets(z).items():
                it=rows(z,part,ss)
                for rn,h in it:
                    if '400' in h and '700' in h:break
                    if rn>10:break
                if not all(str(w) in h for w in WAVES):count['unreadable_sheet']+=1;continue
                ix={k:i for i,k in enumerate(h)};wi=[ix[str(w)] for w in WAVES]
                patch='Patch recoded 9Apr25' if 'Patch recoded 9Apr25' in ix else 'Patch'
                for n,v in it:
                    if not any(v):continue
                    v+=['']*max(0,len(h)-len(v))
                    def get(k):return text(v[ix[k]]) if k in ix else ''
                    museum,cat,comb,ind=[get(k) for k in ('MuseumCode','Catalog_Number','Museum_CatNum','Individual')]
                    vid=make_voucher(museum,cat,comb,ind)
                    sp=name(get('JetzSpecies')); orig=name(get('OriginalSpecies'));sx=get('Sex').lower()
                    sx={'m':'male','male':'male','f':'female','female':'female'}.get(sx,'')
                    sig='';a=b=None
                    try:
                        curve=np.asarray([v[j] for j in wi],dtype='<f8')
                        if np.isfinite(curve).all() and curve.min()>=0 and curve.max()>0 and curve.max()<=105:
                            curve[curve==0]=0
                            sig=hashlib.sha256(curve.tobytes()).hexdigest()
                            a=float(curve.min());b=float(curve.max())
                            low=a if low is None else min(low,a);high=b if high is None else max(high,b)
                    except (ValueError,OverflowError):pass
                    rec=[book,sheet,n,get('Source'),sp,orig,get(patch).casefold(),sx,museum,cat,comb,ind,vid,sig,a,b,get('Angle of measurement'),get('spectrophotometer')]
                    dest.write(json.dumps(rec,ensure_ascii=False,separators=(',',':'))+'\n')
                    count['rows']+=1;count['valid_visible']+=bool(sig);count['voucher']+=bool(vid)
                    if count['rows']%5000==0:print(f'{p.stem}: {count["rows"]} source rows, {time.monotonic()-t:.0f}s',flush=True)
    tmp.replace(out)
    m=dict(path=f['path'],digest=file_sha(out),code=file_sha(Path(__file__)),counts=count,low=low,high=high,source=f['sha256'])
    save(meta,m);return m

def main():
    assert file_sha(ENTRY)==read(D/'protocol.json')['entrypoint_sha256'] and read(D/'registration.json')['state']=='running'
    files=read(D/'source-files.json')
    assert len(files)==14
    (D/'shards').mkdir(exist_ok=True)
    start=time.monotonic();done=[]
    print('Start: physical source rows, 0/14 author files, CPU',flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        for f in as_completed([ex.submit(scan,x) for x in files]):
            done.append(f.result());t=time.monotonic()-start
            print(f'{len(done)}/14 complete, {t:.0f}s elapsed, estimate {t*(14-len(done))/len(done):.0f}s remaining',flush=True)
    save(D/'measurement.json',dict(files=sorted(done,key=lambda a:a['path']),columns=HEADER,wavelengths=WAVES,reader=file_sha(Path(__file__).with_name('bird_spectrum_rows.py')),schema_reader=file_sha(Path(__file__).with_name('bird_workbook_schema.py'))))
if __name__=='__main__':main()
