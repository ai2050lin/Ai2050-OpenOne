"""Read-only file and count checks for the P4465 secondary diagnostics."""
import csv
from collections import Counter
import p4465_coverage as co, p4465_native as n, p4465_precision as fail
import p4465_trial as t,p4465_predict as p
from p4465_predict import (BASE,src,parent,file_sha,host,need,read,save,Path,check_write,np,SCALES)
def rows(d,filename):
    with (d/filename).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def main():
    check_write(BASE,2**20)
    receipt=read(BASE/'verification.json')
    need(file_sha(BASE/'verification.json')==co.REF,'prior')
    extra={}
    for x in [co,fail,n]:
        pf=read(x.PF)
        host.reviewed(x.design()[0],x.ROOT,pf['preflight_id'])
        idx=read(x.D/'index.json')
        need(idx['state']==('failed' if x==fail else 'completed') and idx['run_id'] is None and
             idx['files']==src.inventory(x.D),'artifacts')
        extra[x.__name__]=dict(preflight=pf['preflight_id'],status=idx['state'],index=file_sha(x.D/'index.json'),
                    plan=file_sha(x.PLAN),receipt=file_sha(x.PF),start=idx['start'],end=idx['end'])
    need(extra[fail.__name__]['index']==read(n.PLAN)['analysis']['selection']['extra']['failed'],'failure')
    need('raw replay down 101' in read(fail.D/'index.json')['error'],'initial')
    need(read(n.D/'runtime.json')['plan']==file_sha(n.PLAN),'runtime')
    table=rows(t.D,'cases.csv')
    forecast=rows(p.D,'cases.csv')
    summary=rows(co.D,'pairs.csv')
    prec=read(n.D/'conclusion.json')
    tokens=rows(n.D,'cases.csv')
    actual=rows(co.D,'facts.csv')
    need(len(table)==len(forecast)==len(tokens)==2048 and len(actual)==188,'support')
    q=p.c.prior()
    with np.load(t.D/'observed.npz') as obs:
        for arm in SCALES:
            select=[i for i,r in enumerate(table) if i>=256 and r['strict']=='True']
            lost=[i for i in select if table[i][arm+'_lost']=='True']
            ties=[i for i in lost if tokens[i][arm+'_tie']=='True']
            record=next(x for x in prec['numerical_summary'] if x['arm']==arm)
            arr=obs[arm]
            need(len(ties)==record['ties'] and set(ties)=={i for i in select if arr[i,2]==arr[i,3]},'ties')
            need(abs(1-record['continuous']/record['original']-record['gain'])<1e-12,'gain')
            for level in ['rows','species']:
                who=lambda i:i if level=='rows' else i//16
                scores={a:max(float(forecast[k][arm+'_full_risk']) for k in select if who(k)==a) for a in set(map(who,select))}
                targets=set(map(who,lost))
                bound=min(scores[i] for i in targets)
                row=next(v for v in summary if v['arm']==arm and v['level']==level and v['panel']=='strict' and v['method']=='full')
                need(len(targets)==int(row['hits']) and sum(x>=bound for x in scores.values())==int(row['inclusive100']),'coverage')
            for item in [v for v in actual if v['arm']==arm]:
                ix=[i for i in select if table[i]['symbol']==item['symbol'] and table[i]['field']==item['field']]
                values={table[i][arm+'_actual'] for i in ix}
                need(len(ix)==8 and (str(len(values)==1 and not values.intersection({'other',item['correct_initial']}))==item['both_names_new']),'consistency')
    out=dict(verified=True,primary=file_sha(BASE/'verification.json'),script=file_sha(Path(__file__)),extra=extra,
        coverage=read(co.D/'conclusion.json'),precision=prec)
    dst=BASE/'checks.json'
    if not dst.exists():save(dst,out)
    need(read(dst)==out,'checks')
    print(parent.now(),'verified',file_sha(dst))
if __name__=='__main__':main()
