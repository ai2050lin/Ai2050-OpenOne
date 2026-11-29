"""Discovery-only conditional factor estimates and family-wise held-out forecasts."""
from collections import Counter,defaultdict
import numpy as np
from colour_activation_readout import OUT,PARENT,file_sha,lines,read,save,write_lines
from colour_community_fields import bits

SIMPLE=['zero','mean_s','mean_a_mean_g','activity_scale','confidence_scale','both_scales']
NAMES=SIMPLE+['only_A','only_g','A_calibrated_g','g_scaled_A']


def rms(x):
    return np.sqrt(np.mean(x*x,axis=-1))


def load_data(split):
    rows=lines(OUT/f'{split}-events.jsonl')
    with np.load(OUT/f'{split}-sensitivity.npz',allow_pickle=False) as z:
        assert [r['case_id'] for r in rows]==z['ids'].tolist()
        g=z['g'].astype(float)
    with np.load(PARENT/f'{split}-fields.npz',allow_pickle=False) as z:
        ix={v:j for j,v in enumerate(z['ids'].tolist())}
        sel=[ix[r['case_id']] for r in rows]
        a=bits(z['a'][sel]).astype(float);s=z['attr'][sel].astype(float)
    return rows,a,g,s


def eligible(r,frame):
    return r['native_valid'] and r['representative'] and r['colour'] and r['frame']==frame


def label(r):
    return r['domain']+'/'+str(r['top_id'])


def fit():
    rows,a,g,s=load_data('discovery')
    grouped=defaultdict(list)
    for i,r in enumerate(rows):
        if eligible(r,0):
            grouped[label(r)].append(i)
    ids=sorted(k for k,ii in grouped.items() if len(ii)>=4)
    stats=defaultdict(list);record={}
    for k in ids:
        ii=grouped[k];assert len({rows[i]['family'] for i in ii})==len(ii)
        q=np.array([rows[i]['q'] for i in ii])
        for name,x in [('a',a[ii]),('g',g[ii]),('s',s[ii])]:
            stats[name].append(x.mean(0))
        stats['direction'].append((g[ii]/q[:,None]).mean(0) if min(q)>1.e-9 else np.full(g.shape[1],np.nan))
        record[k]=dict(train_ids=[rows[i]['case_id'] for i in ii],mean_q=float(q.mean()),
                mean_activity=float(rms(a[ii]).mean()),mean_rms_s=float(rms(s[ii]).mean()))
    np.savez_compressed(OUT/'frozen-factors.npz',labels=ids,**{k:np.array(v) for k,v in stats.items()})
    save(OUT/'fit.json',dict(groups=record,factors_sha=file_sha(OUT/'frozen-factors.npz')))
    print('Frozen discovery means in',len(ids),'source/token strata',flush=True)


def vectors(a,g,stats,averages,r):
    ma,mg,ms,direction=averages
    a_scale=r['activity_rms']/stats['mean_activity']; qscale=r['q']/stats['mean_q']
    return dict(zero=np.zeros_like(a),mean_s=ms,mean_a_mean_g=ma*mg,
        activity_scale=ms*a_scale,confidence_scale=ms*qscale,both_scales=ms*a_scale*qscale,
        only_A=a*mg,only_g=ma*g,A_calibrated_g=(a*direction*r['q'] if r['q']>1.e-9 else np.full_like(a,np.nan)),g_scaled_A=ma*g*a_scale)


def score(r,a,g,s,stats,averages):
    forecasts=vectors(a,g,stats,averages,r); metrics={}
    norm=float(np.linalg.norm(s))
    for name,pred in forecasts.items():
        if not np.isfinite(pred).all():
            continue
        diff=pred-s;err=float(rms(diff));j=int(np.argmax(np.abs(diff)));d=float(np.linalg.norm(pred)*norm)
        metrics[name]=dict(rmse=err,nrmse=err/stats['mean_rms_s'],cosine=float(pred@s/d) if d else None,
            residual_energy=float(diff@diff),worst_unit=j,worst_prediction=float(pred[j]),worst_true=float(s[j]),worst_error=float(diff[j]))
    ma,mg,_,_=averages
    interaction=(a-ma)*(g-mg)
    assert np.max(np.abs(a*g-(ma*mg+(a-ma)*mg+ma*(g-mg)+interaction)))<1e-10
    return metrics,float(rms(interaction))


def evaluate():
    rows,a,g,s=load_data('holdout'); training=lines(OUT/'discovery-events.jsonl')
    fit=read(OUT/'fit.json');assert file_sha(OUT/'frozen-factors.npz')==fit['factors_sha']
    with np.load(OUT/'frozen-factors.npz',allow_pickle=False) as f:
        means={k:[f[t][j] for t in ('a','g','s','direction')] for j,k in enumerate(f['labels'].tolist())}
    num=Counter(label(r) for r in rows if eligible(r,1))
    cells=sorted(k for k,n in num.items() if n>=4 and k in means)
    for r in training+rows:
        r['scores']=None;r['interaction_rms']=None;k=label(r)
        if r['split']=='discovery':
            reason='发现数据，只用于拟合'
        elif not r['native_valid']:
            reason='父档拼写组分数复核未过门'
        elif not r['representative'] or r['frame']!=1:
            reason='同家族非代表物名或非留出问法'
        elif not r['colour']:
            reason='实际首词未匹配预定基本色'
        elif k not in cells:
            reason='同来源、同首词的发现或留出家族不足四个'
        else:
            j=r['row'];r['scores'],r['interaction_rms']=score(r,a[j],g[j],s[j],fit['groups'][k],means[k])
            reason=None
        r['missing_forecast']=reason
    full=training+rows
    write_lines(OUT/'case_results.jsonl',full)
    panel=[r for r in rows if r['scores']]
    assert len(panel)==len({(r['domain'],r['family']) for r in panel})
    ds=Counter(r['domain'] for r in panel);ws=Counter(r['word'] for r in panel)
    def metrics(rs,name,field='nrmse'):
        values=[r['scores'][name][field] for r in rs if name in r['scores'] and r['scores'][name][field] is not None]
        return float(np.mean(values)) if values else None
    bycell={k:{method:metrics([r for r in panel if label(r)==k],method) for method in NAMES} for k in cells}
    domain={d:{m:float(np.mean([z[m] for k,z in bycell.items() if k.split('/')[0]==d and z[m] is not None])) for m in NAMES} for d in ds}
    macro={m:float(np.mean([v[m] for v in bycell.values() if v[m] is not None])) for m in NAMES}
    intervals={};rng=np.random.default_rng(3231); boot=[]
    for k in cells:
        rs=[r for r in panel if label(r)==k]
        arr=np.array([[r['scores'][m]['nrmse'] for m in SIMPLE+['only_A','only_g']] for r in rs])
        ix=rng.integers(0,len(rs),size=(10000,len(rs)));boot.append(arr[ix].mean(1))
    joint=np.mean(boot,axis=0);names=SIMPLE+['only_A','only_g'];verdict={}
    support=len(panel)>=20 and sum(n>=8 for n in ds.values())>=2 and len(ws)>=2
    for method,other in [('only_A','only_g'),('only_g','only_A')]:
        intervals[method]={};ok=support
        for competitor in [other]+SIMPLE:
            delta=joint[:,names.index(competitor)]-joint[:,names.index(method)]
            lower=float(np.quantile(delta,.05/14))
            gain=1-macro[method]/macro[competitor]
            intervals[method][competitor]=dict(relative_gain=gain,lower=lower)
            ok=ok and gain>=.1 and lower>0
        verdict[method]=bool(ok and all(v[method]<v[other] for v in domain.values()))
    wrong=[r for r in panel if not r['correct_first']]
    save(OUT/'conclusion.json',dict(cases=len(full),families=len(panel),cells={k:sum(label(r)==k for r in panel) for k in cells},
        domains=dict(ds),words=dict(ws),macro=macro,bycell=bycell,bydomain=domain,intervals=intervals,passed=verdict,
        correct_first=len(panel)-len(wrong),wrong_first=[r['case_id'] for r in wrong],all_valid=sum(r['native_valid'] for r in full),
        worst={m:max(panel,key=lambda r:r['scores'][m]['nrmse'])['case_id'] for m in NAMES if all(m in r['scores'] for r in panel)},
        no_forecast=dict(Counter(r['missing_forecast'] for r in full if r['missing_forecast'])),
        shape_control='Matching cue-free separate request archive retains B39 output residual but no B39 native A. No qualified semantic negative in verified materials.',gpu_runs=0))
    print('Held families',len(panel),'macro errors',macro,'frozen gates',verdict,flush=True)
