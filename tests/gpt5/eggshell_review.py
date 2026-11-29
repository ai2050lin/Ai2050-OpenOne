"""Independent byte and score checks for the eggshell source experiment."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import gzip
import json
import numpy as np
import zipfile
from eggshell_source_audit import OUT, read, save

def verify():
    core=read(OUT/'conclusion.json');proxy=read(OUT/'proxy.json')
    cases=[json.loads(line) for line in (OUT/'case_results.jsonl').read_text('utf8').splitlines()]
    assert len(cases)==len({v['case_id'] for v in cases})==core['total_cases']
    with zipfile.ZipFile(OUT/'spectra.zip') as z:raw=gzip.decompress(z.read('reflectance_data.RData'))
    optical=[v for v in cases if v['source_id']]
    previous=-1
    for v in sorted(optical,key=lambda r:int(r['source_id'][2:])):
        encoded=np.asarray(v['spectrum'],dtype='>f8').tobytes()
        offset=raw.find(encoded,previous+1)
        assert offset>previous, v['source_id']
        previous=offset
    wl=read(OUT/'wavelengths.json')
    assert np.allclose(wl,np.arange(300,701))
    assert len(optical)==636 and sum(v['source_key_verified'] for v in optical)==5
    assert all(v['model']['measured'] is False and v['model']['token'] is None for v in cases)
    with (OUT/'book.csv').open(encoding='utf-8-sig') as f:book=list(csv.DictReader(f,delimiter=';'))
    assert Counter(v['Egg_colour'].lower() for v in book)==Counter({**core['counts'],'na':1})
    assert len({v['family'] for v in optical if v['source_key_verified']})==5
    groups=defaultdict(list)
    for v in proxy['rows']:
        if v['near'] is not None:
            correct=float(v['book']=='blue')
            groups[v['family']].append((correct-v['near'])**2-(correct-v['pred'])**2)
    diff=sum(sum(ls)/len(ls) for ls in groups.values())/len(groups)
    assert abs(diff-proxy['metrics']['near_matched']['mean'])<1e-12
    save(OUT/'validation.json',dict(cases=len(cases),spectra_verified_by_independent_xdr_bytes=len(optical),verified_points=len(wl)*len(optical),
        range_nm=[min(wl),max(wl)],book_rows=len(book),missing_book=1,near_family_n=len(groups),independent_brier_improvement=diff,model_fields_absent=True))

if __name__=='__main__':verify()
