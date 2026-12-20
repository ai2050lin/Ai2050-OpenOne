"""End-to-end local verification and summary including the matched-control supplement."""
from pathlib import Path
from types import SimpleNamespace
import p4455_audit as audit
import p4455_match as match
from p4455_run import p,src,metrics,D,read,cap,np,need,check_write,file_sha,freeze

def main():
    root=src.OUT.parent
    check_write(root,3*2**30)
    args=SimpleNamespace(action='verify')
    src.run(args)
    audit.audit()
    match.main(args)
    rep=read(match.HERE/'conclusion.json')
    panel=read(D/'conclusion.json')
    q=p.questions()
    base=audit.read_csv(D/'cases.csv')
    controls=audit.read_csv(match.HERE/'cases.csv')
    mapping={v:k for k,g in zip(q['design']['colors'],q['design']['choices'],strict=True) for v in g}
    ids=list(mapping)
    for label in match.ARMS:
        path=match.HERE if label not in ['base','off'] else match.SUB
        with np.load(path/(label+'.npz'),allow_pickle=False) as f:
            a=f['scores']
            v=f['raw'].astype(float)
            need(np.all(a[:,13]>=v.max(1)) and np.all(a[:,13]>=a[:,14]),'top scores')
            for j,tokens in enumerate(q['design']['choices']):
                need(np.max(abs(np.logaddexp.reduce(v[:,[ids.index(t) for t in tokens]],axis=1)-a[:,j]))<1e-5,'pooling')
            for i,(item,ctrl) in enumerate(zip(base,controls,strict=True)):
                need(item['case_id']==ctrl['case_id'],'alignment')
                if label in ['base','off']:
                    need(item[label+'_answer']==ctrl[label] and item[label+'_M']==ctrl[label+'_M'],'replayed outputs')
                if a[i,11] in mapping:need(v[i,ids.index(a[i,11])]==a[i,13],'raw top')
    summary=[]
    for r,role in [('0','exterior'),('1','interior')]:
        for baseline in ['white','other']:
            ds=panel['strict'][r]['details']['-1'][baseline]
            for name,record in ds['arms'].items():
                summary.append(dict(role=role,baseline=baseline,n=ds['rows'],names=ds['names'],arm=name,
                    loss=record['lost'],colour_flip=record['flip'],equal_name_rate=record['fraction']))
            for name,record in rep['roles'][r]['arms']['all'].items():
                if name not in ('base','off'):
                    a=record[baseline]
                    summary.append(dict(role=role,baseline=baseline,n=a['n'],names=a['names'],arm=name,
                        loss=a['lost'],colour_flip=a['flips'],equal_name_rate=a['rate']))
    src.write_csv(root/'comparison.csv',summary)
    entries=[]
    for folder in [root,src.OUT,p.PILOT.parent,p.ROOT,match.OUT]:
        plan=read(folder/'plan.json')
        pf=read(folder/'preflight.json')
        idx=read(folder/'local/index.json')
        need(p.digest(plan)==pf['plan_sha256'] and p.validate_plan(plan)==(pf['acquisition_key'],pf['analysis_key']),'preflight')
        if idx['state']=='failed':
            archived=src.c.HERE/('p4455_attempt1' if folder==root else 'p4455_pilot1')
            for path in archived.glob('*.py'):
                need(file_sha(path)==plan['analysis']['selection']['scripts'][path.name],'failed source')
        entries.append(dict(path=folder.relative_to(root).as_posix(),state=idx['state'],start=idx['start'],end=idx['end'],
                receipt=pf['preflight_id'],receipt_sha=file_sha(folder/'preflight.json'),index_sha=file_sha(folder/'local/index.json')))
    proof=dict(phase=4455,same_machine=True,archived=False,runs=entries,
        main_white=read(root/'status.json')['white_by_role'],path=panel['path_pass'],
        followup={k:v['passed'] for k,v in rep['roles'].items()},
        status=file_sha(root/'status.json'),comparison=file_sha(root/'comparison.csv'),script=file_sha(Path(__file__).resolve()))
    freeze(root/'verification.json',proof)
    print('verified',file_sha(root/'verification.json'),sum(x.stat().st_size for x in root.rglob('*') if x.is_file()))

if __name__=='__main__':main()
