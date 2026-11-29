"""Independently reconstruct squared-loss contrasts and build a portable replay."""
import json
from pathlib import Path
import numpy as np
from colour_unit_gain import OUT,RAW,CONDITIONAL,read,save,file_sha
from colour_unit_community import lines
from colour_community_fields import bits

PAGE='物品原值-3D.html'

def review():
    qmap={q['case_id']:q for q in lines(OUT/'case_results.jsonl')}
    pairs=lines(RAW/'pairs.jsonl')
    by={(e['family'],e['genus_index'],e['frame']):e['ids'] for e in pairs}
    rows={e['id']:e for e in lines(OUT/'edge-results.jsonl')}
    with np.load(OUT/'native.npz') as z:
        ix={k:i for i,k in enumerate(z['ids'].tolist())};a=bits(z['a'])
    with np.load(CONDITIONAL/'held-means.npz') as z:
        bank=dict(zip(z['keys'].tolist(),z['means']))
    selection=read(OUT/'frozen-units.json');s=read(OUT/'conclusion.json')
    assert s['frozen_sha256']==file_sha(OUT/'frozen-units.json')
    assert len(rows)==192 and len(qmap)==1152 and len(selection['discovery_edges'])==96
    assert set(selection['discovery_edges']).isdisjoint(rows)
    def target(keys,field):
        l,r=keys
        d=a[ix[r]].astype('f8')-a[ix[l]]
        if field=='residual':
            d-=bank[qmap[r]['mean']['key']]-bank[qmap[l]['mean']['key']]
        return d
    def calc(e,field):
        f,g,w=e['family'],e['genus_index'],e['frame']
        t=target(by[f,g,w],field);c=selection['coefficients'][field]
        forecast=lambda h:np.mean([target(by[f,h,j],field) for j in (0,1)],axis=0)
        o=c['own']*forecast(g);p=c['peer']*forecast(1-g)
        return t,o,p,(o-p)*(2*t-o-p)
    max_total=0.;max_field=0.;summaries={};matches={}
    with np.load(OUT/'unit-summary.npz') as summary:
        for field in ('raw','residual'):
            agg=[];q95={};top=selection['groups'][field]['32']['top']
            assert top==np.argsort(-summary[field+'_discovery_mean'],kind='stable')[:32].tolist()
            var=summary[field+'_discovery_variance']
            for k,group in selection['groups'][field].items():
                kept=set(group['top'])
                assert len(kept)==int(k) and len(group['matched'])==len(group['random'])==128
                for m in [group['nearest'],*group['matched']]:
                    left={j for j,i in m};right={i for j,i in m}
                    assert len(left)==len(right)==len(m) and not kept & right and left<=kept
                    assert all(.8-1e-12<=var[c]/var[j]<=1.25+1e-12 for j,c in m)
            for e in pairs:
                if e['id'] not in rows:continue
                t,o,p,b=calc(e,field);r=rows[e['id']][field];agg.append(b)
                max_total=max(max_total,abs(b.sum()-r['total']))
                for k in ('1','4','16','32'):
                    sel=selection['groups'][field][k]['top'];max_total=max(max_total,abs(b[sel].sum()-r[k]))
                for n in ('min','max','worst_own'):
                    point=r[n];u=point['unit']
                    assert max(abs(v[u]-point[key]) for v,key in zip((t,o,p,b),('target','own','peer','gain')))<1e-7
                assert np.isclose(b.min(),r['min']['gain']) and np.isclose(b.max(),r['max']['gain'])
            agg=np.stack(agg);avg=agg.mean(0)
            assert len(agg)==192
            max_field=max(max_field,float(np.max(abs(avg-summary[field+'_mean']))))
            for k,group in selection['groups'][field].items():
                totals=[avg[indices].sum() for indices in group['random']]
                assert np.isclose(np.quantile(totals,.95),s['fields'][field]['budgets'][k]['random_q95'])
            j=top[0];summaries[field]=dict(unit=j,positive_edges=int((agg[:,j]>0).sum()),negative_edges=int((agg[:,j]<0).sum()),
                native_change_sd=float(np.sqrt(var[j])),largest_residual_unit_cases=sum(r[field]['worst_own']['unit']==j for r in rows.values()),
                minimum=float(agg[:,j].min()),maximum=float(agg[:,j].max()))
            matches[field]=len(set(top)&set(selection['groups'][field]['32']['variance']))
    assert max_total<1e-7 and max_field<1e-8
    worst=min(rows.values(),key=lambda r:r['residual']['32'])
    best=max(rows.values(),key=lambda r:r['residual']['32'])
    strict=next(r for r in rows.values() if r['strict_match'])
    selected=[(worst['id'],worst['residual']['min']['unit']),(best['id'],best['residual']['max']['unit']),(strict['id'],6914),
              (next(e['id'] for e in pairs if e['stage']=='discovery'),17)]
    probes=[]
    for eid,j in selected:
        e=next(x for x in pairs if x['id']==eid);keys=e['ids']
        forecasts={f:[float(v[j]) for v in calc(e,f)] for f in ('raw','residual')} if eid in rows else {}
        probes.append(dict(pair=eid,case=keys[1],name=e['names'][1],unit=j,values=[float(a[ix[k],j]) for k in keys],
            forecasts=forecasts,token=[qmap[k]['input_token'] for k in keys],position=[qmap[k]['position'] for k in keys],
            output=e['outputs'],references=e['references']))
    save(OUT/'view-check.json',dict(probes=probes))
    save(OUT/'validation.json',dict(held=len(rows),cases=len(qmap),dimensions=a.shape[1],max_total_error=float(max_total),
        max_mean_error=float(max_field),first_unit=summaries,variance_overlaps=matches,worst=worst['id'],best=best['id']))
    # Keep parent native values and word-conditional means byte-for-byte in the portable page.
    html=(CONDITIONAL/PAGE).read_text('utf8')
    html=html.replace('B39 原值与同词残差','物种跨问法 · B39 单元预测收益')
    html=html.replace('<label>预测来源','<label hidden>预测来源')
    controls='<label>比较量 <select id="gainField"><option value="raw">原始活动差</option><option value="residual">扣除同词均值</option></select></label><label>冻结单元数 <select id="budget"><option>1</option><option>4</option><option>16</option><option selected>32</option></select></label>'
    html=html.replace('<canvas ',controls+'\n<canvas ',1)
    html=html.replace('<dl>','<dl><dt>所选单元的实测差 / 同物对预测 / 另一属预测 / 平方误差收益</dt><dd id="gainValues"></dd><dt>发现名单</dt><dd id="membership"></dd>',1)
    token="el('query').value=decodeURIComponent"
    assert html.count(token)==1
    js=Path(__file__).with_name('colour_gain_view.js').read_text('utf8')
    ranks={field:v['32']['top'] for field,v in selection['groups'].items()}
    js=js.replace('/*UNITS*/',json.dumps(ranks)).replace('/*COEFF*/',json.dumps(selection['coefficients']))
    (OUT/PAGE).write_text(html.replace(token,js+'\n'+token),encoding='utf8')
    print('Verified all native coordinates, four budgets and two targets for 192 held comparisons.',flush=True)

if __name__=='__main__':review()
