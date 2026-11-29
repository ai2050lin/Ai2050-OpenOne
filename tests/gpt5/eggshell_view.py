"""Standalone external-evidence viewer for the frozen eggshell archive."""
from pathlib import Path
import json
from eggshell_source_audit import OUT, read, save

PAGE='物品原值-3D.html'
def render():
    data=[json.loads(s) for s in (OUT/'case_results.jsonl').read_text('utf8').splitlines()]
    w=read(OUT/'wavelengths.json')
    markup=Path(__file__).with_name('eggshell_view.html').read_text('utf8')
    encode=lambda x:json.dumps(x,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    (OUT/PAGE).write_text(markup.replace('/*DATA*/',encode(data)).replace('/*WAVES*/',encode(w)),encoding='utf8')
    save(OUT/'lookup.json',[dict(id=r['case_id'],name=r['english'] or r['name'],taxon=r['name'],aliases=[r['source_id']] if r['source_id'] else [],measured=False) for r in data])
    picked=next(r for r in data if r['name']=='Fulmarus glacialis')
    blank=next(r for r in data if r['book'] and not r['source_id'])
    save(OUT/'view-check.json',dict(count=len(data),spectra=sum(bool(r['spectrum']) for r in data),picked=picked['case_id'],alternate=picked['english'],wave=500,raw=picked['spectrum'][w.index(500)],blank=blank['case_id']))

if __name__=='__main__':render()
