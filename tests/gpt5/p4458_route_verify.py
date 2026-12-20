"""Read back the original three P4458 runs and the additional productive-path intervention."""
from types import SimpleNamespace
import p4458_verify as audit
import p4458_route as t
from p4458_run import ROOT,need,read,file_sha,freeze,src,Path,check_write,np

def main():
    check_write(ROOT,4*2**30)
    need(file_sha(ROOT/'verification.json')=='f228a4dec9b791b2cb82b6b8ae4cb30205fc20362225f801eba32955830db6fa','baseline')
    prior=read(ROOT/'verification.json')
    need(prior['script']==file_sha(Path(audit.__file__)) and all(file_sha(ROOT/k)==v for k,v in prior['reports'].items()),'reports')
    need(prior['runs']==[audit.manifest(m) for m in [audit.a,audit.f,audit.x]],'previous inputs')
    t.main(SimpleNamespace(action='verify'))
    results=read(t.D/'conclusion.json')
    cases=audit.tab(t.D/'cases.csv')
    pairs=audit.tab(t.D/'pairs.csv')
    test=audit.tab(t.OLD_DIR/'pairs.csv')
    lookup={(r['first'],r['second']):r for r in test}
    need(len(pairs)==len(lookup)==252 and len(cases)==1600,'coverage')
    for p in pairs:
        old=lookup[p['first'],p['second']]
        need(p['D00']==old['base'] and p['D11']==old['all'] and p['group']==old['group'],'endpoints')
    rows=[]
    for label,ix in dict(old0=t.TRAIN[0],old1=t.TRAIN[1],**t.INDICES).items():
        valid=[p for p in pairs if p['group']==label]
        sel={'D':valid,'M':[cases[i] for i in ix],
             'white':[p for p in valid if p['white']=='True'],'nonwhite':[p for p in valid if p['white']=='False']}
        for k,sub in sel.items():
            ref=results['frames'][label][k]
            a,b,c,d=[np.array([float(v[('M' if k=='M' else 'D')+u]) for v in sub]) for u in t.ARMS]
            denom=np.linalg.norm(b-a)
            left=np.linalg.norm(c-a)/denom
            alone=np.linalg.norm(d-b)/denom
            rest=((c-a)+(b-d))@(b-a)*.5/denom**2
            need(np.allclose([left,alone,rest+ref['z']],[ref['rescue'],ref['only'],1],rtol=0,atol=1.e-10),'ratios')
            z=dict(frame=label,measure=k,n=ref['n'],names=ref['names'],total=ref['total'],rescue=left,only=alone,
                   share=ref['z'],rest=rest,interaction=ref['interaction'])
            for metric,ci in zip(('rescue','only','share'),ref['ci'],strict=True):z[metric+'_low'],z[metric+'_high']=ci
            for u in t.ARMS:z['hits'+u]=sum(int(v['hits'+u]) for v in sub) if k!='M' else None
            rows.append(z)
    src.write_csv(t.ROOT/'summary.csv',rows)
    result=dict(runs=prior['runs']+[audit.manifest(t)],original=file_sha(ROOT/'verification.json'),
                table=file_sha(t.ROOT/'summary.csv'),script=file_sha(Path(__file__)),
                scope='All four local runs, exact prefix replays required, all exposed, no registry or upload.')
    freeze(t.ROOT/'verification.json',result)
    print('verified',file_sha(t.ROOT/'verification.json'))
if __name__=='__main__':main()
