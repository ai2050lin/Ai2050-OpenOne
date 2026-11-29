"""Render catalogue-level spectra and unlinked camera rows in separately labelled spaces."""
from pathlib import Path
import json
import numpy as np
from egg_clutch_identity import OUT,read,save

PAGE='物品原值-3D.html'
def render():
    xs=[json.loads(l) for l in (OUT/'case_results.jsonl').read_text('utf8').splitlines()]
    cie=np.loadtxt(OUT/'CIE_xyz_1931_2deg.csv',delimiter=',');illum=np.loadtxt(OUT/'CIE_std_illum_D50.csv',delimiter=',');grid=np.arange(400,701)
    w=np.column_stack([np.interp(grid,cie[:,0],cie[:,i]) for i in (1,2,3)])*np.interp(grid,illum[:,0],illum[:,1])[:,None]
    for x in xs:
        if x.get('spectrum'):
            ratios=np.asarray(x['spectrum'])@w/(100*w.sum(axis=0));d=6/29
            a,b,c=np.where(ratios>d**3,np.cbrt(ratios),ratios/(3*d*d)+4/29)
            x['lab']=[116*b-16,500*(a-b),200*(b-c)]
    temp=Path(__file__).with_name('egg_clutch_view.html').read_text('utf8')
    (OUT/PAGE).write_text(temp.replace('/*DATA*/',json.dumps(xs,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')),encoding='utf8')
    save(OUT/'lookup.json',[dict(id=r['case_id'],name=(r['english'] or [r['taxon'] or r['id']])[0],taxon=r['taxon'] or '',aliases=[r['id'],*r['english'][1:]],measured=False) for r in xs])
    pick=min((r for r in xs if r.get('comparison',{}).get('fold')=='confirm'),key=lambda x:x['comparison']['improvement'])
    camera=next(r for r in xs if r['kind']=='photo' and None not in r['rgb'])
    missing=next(r for r in xs if r['kind']=='lot' and not r['spectrum'])
    save(OUT/'view-check.json',dict(cases=len(xs),lot=pick['case_id'],value=pick['spectrum'][100],species=pick['taxon'],camera=camera['case_id'],rgb=camera['rgb'],missing=missing['case_id'],spectra=sum(bool(r.get('spectrum')) for r in xs),rgb_points=sum(r['kind']=='photo' and None not in r['rgb'] for r in xs)))
if __name__=='__main__':render()
