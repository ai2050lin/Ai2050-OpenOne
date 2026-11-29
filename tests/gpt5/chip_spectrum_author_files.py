"""Fetch the authoritative analysis input selected by the paper's own frozen R script."""
from urllib.parse import quote
import requests
from chip_spectrum_prereg import D,read,save,file_sha

def fetch():
    run=read(D/'registration.json');assert run['state']=='running'
    src=read(D/'sources.json');code=(D/'source/allfigs.R').read_text(encoding='utf8')
    assert 'LABELLING_DATA = "Kyle"' in code and 'contains duplicated subjects' in code
    reason=dict(commit=src['commit'],analysis_script_sha=file_sha(D/'source/allfigs.R'),reason='The author script identifies duplicated subjects in the Julian input and selects the Kyle table for the same English open task. Apply this published source correction before obtaining that table or inspecting outcome scores. Original inputs, split, measures and thresholds retained. Use published 80-chip subset and verify the other source independently.',scored=False)
    save(D/'source-selection.json',reason)
    files={}
    for n in ('color labeling tsimane english spanish oct 2015 v4.csv','sparse_chips_to_use.rda'):
        url='https://raw.githubusercontent.com/languageMIT/color/'+src['commit']+'/'+quote(n)
        res=requests.get(url,timeout=(8,28));res.raise_for_status()
        p=D/'source'/n;p.write_bytes(res.content);files[n]=dict(url=url,sha256=file_sha(p),size=len(res.content))
    save(D/'corrected-source-hashes.json',files)
if __name__=='__main__':fetch()
