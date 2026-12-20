"""Reverify the three P4458 receipts, frozen inputs, per-row outputs and decisions on CPU."""
from types import SimpleNamespace
import csv
from collections import Counter
import p4458_run as a
import p4458_factor as f
import p4458_exchange as x
from p4458_run import (D,ROOT,np,read,file_sha,digest,need,check_write,freeze,src,Path,validate_plan)

def tab(p):
    with p.open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))

def manifest(m):
    p=read(m.ROOT/'plan.json')
    r=read(m.PF)
    idx=read(m.D/'index.json')
    need(digest(p)==r['plan_sha256'] and validate_plan(p)==(r['acquisition_key'],r['analysis_key']),'plan')
    need(idx['state']=='completed' and idx['run_id'] is None and idx['files']==src.inventory(m.D),'frozen')
    return dict(panel=m.ROOT.relative_to(ROOT).as_posix(),receipt=r['preflight_id'],plan=r['plan_sha256'],
                index=file_sha(m.D/'index.json'),files=len(idx['files']),receipt_sha=file_sha(m.PF),
                status=idx['state'],start=idx['start'],end=idx['end'])

def probe():
    dec=tab(D/'cases.csv')
    details=tab(D/'breakdown.csv')
    losses=tab(D/'pair_losses.csv')
    r=read(D/'conclusion.json')
    params=read(f.D/'conclusion.json')
    cases=tab(f.D/'targets.csv')
    ab=a.frozen.read_pairs()
    need(len(dec)==664 and len(details)==960 and len(losses)==171 and len(ab)==57,'readouts')
    out=[]
    for k in a.INDICES:
        d=[v for v in details if v['cell']==k]
        z=[v for v in losses if v['cell']==k]
        lost=[v for v in z if v['lost']=='True']
        causes=Counter(t for v in lost for t in v['reasons'].split('|'))
        for t,n in r[k]['loss']['any'].items():need(causes[t]==n,'guards')
        for side,tag in [('before','within'),('after','extra')]:
            need(sum(s[side]=='True' for s in z)==r[k][tag],'pass')
        bad=sum(float(v['h_opposite'])>.1*min(float(v['min_new']),float(v['min_old'])) for v in d)
        need(bad==r[k]['failures']['fail_opposite'],'opposite')
        row=next(t for t in dec if t['field']=='b33_product' and t['cell']==k)
        v=dict(frame=k,name=row['both_name'],role=row['both_role'],joint=row['both_joint'],
               NP_joint=row['NP_joint'],PN_joint=row['PN_joint'],opposite_over_limit=bad,lost=len(lost))
        for method in ('joint','hold_top16_hard','cal_top16_hard','ideal','name'):
            passes=Counter(int(t['target']) for t in cases if t['cell']==k and t['method']==method and
                float(t['minimum'])>0 and max(float(t[u]) for u in ('opposite','other_name','extra'))<=.1*float(t['minimum']))
            wins=sum(passes[i]==passes[j]==2 for i,j in ab)
            ref=next(s for s in params['selectors'] if s['cell']==k and s['method']==method)
            need(wins==ref['expanded'],'two-way')
            v[method+'_expanded']=wins
        out.append(v)
    src.write_csv(ROOT/'comparison.csv',out)

def intervention():
    data=tab(x.D/'cases.csv')
    table=tab(x.D/'pairs.csv')
    report=read(x.D/'conclusion.json')
    mapping={t['case_id']:t for t in data}
    need(len(data)==len(mapping)==1600 and len(table)==252,'GPU coverage')
    out=[]
    total=0
    for k,indices in dict(old0=a.TRAIN[0],old1=a.TRAIN[1],**a.INDICES).items():
        rows=[data[i] for i in indices]
        selected=[t for t in table if t['group']==k]
        ref=report['frames'][k]
        need(len(selected)==ref['distinct'],'pairs')
        def dose(t):
            return sum(not .98<=float(t[c+'_ratio'])<=1.02 for c in ['ctrl0','ctrl1'])
        miss=sum(map(dose,rows))
        total+=miss
        unavailable=0
        for pair in selected:
            i,j=(mapping[pair[key]] for key in ['first','second'])
            need(i['noun']==j['noun']==pair['noun'] and i['order']==j['order'] and
                 i['role']=='0' and j['role']=='1' and i['base_answer']!=j['base_answer'],'aligned')
            unavailable+=int(dose(i)+dose(j)>0)
        den=sum(float(t['base'])**2 for t in selected)
        for arm,b in ref['arms'].items():
            s=sum(float(t['base'])*(float(t['base'])-float(t[arm])) for t in selected)/den
            need(abs(b['s']-s)<1.e-12,'gap')
            def adopted(t):
                i,j=mapping[t['first']],mapping[t['second']]
                return (i[arm+'_answer']==j['base_answer'],j[arm+'_answer']==i['base_answer'])
            need(sum(sum(adopted(t)) for t in selected)==b['donor'] and
                 sum(all(adopted(t)) for t in selected)==b['joint'],'true swaps')
            out.append(dict(frame=k,arm=arm,pairs=len(selected),names=len({v['noun'] for v in selected}),
                bad_doses_of_640=miss,bad_pairs=unavailable,share=s,lower=b['ci'][0],upper=b['ci'][1],
                donor=b['donor'],joint=b['joint'],same_lost=b['same_lost'],u9998=b['u_center'],white=b['M_center']))
    need((total==0)==report['calibrated'],'calibration')
    src.write_csv(ROOT/'intervention.csv',out)
    return total

def main():
    check_write(ROOT,1024**3)
    args=SimpleNamespace(action='verify')
    a.main(args)
    f.main_run(args)
    x.main(args)
    probe()
    failed=intervention()
    result=dict(runs=[manifest(m) for m in [a,f,x]],parents=a.identity(),script=file_sha(Path(__file__)),
            reports={k:file_sha(ROOT/k) for k in ['comparison.csv','intervention.csv']},
            dose_outside=failed,exposure='Local only, exposed prompts. Original dose gate failed. No independent replication.')
    freeze(ROOT/'verification.json',result)
    print('checked',file_sha(ROOT/'verification.json'),failed,flush=True)

if __name__=='__main__':main()
