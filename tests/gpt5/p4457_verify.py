"""Local CPU verification only. No centre or model calls. Validates existing manifests before recomputation."""
from types import SimpleNamespace
import csv
import p4457_run as host
import p4457_address as addr
import p4457_transfer as failed
import p4457_transfer2 as fresh
import p4457_swap as stop
import p4457_ending as ending
from p4457_run import (D,ROOT,PANELS,ARMS,Path,src,prev,bird,read,file_sha,digest,freeze,need,check_write,np,
                        validate_plan,rms)

def table(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def receipt(module):
    root=module.ROOT
    plan=read(root/'plan.json')
    result=read(root/'preflight.json')
    idx=read(root/'local/index.json')
    need(digest(plan)==result['plan_sha256'] and validate_plan(plan)==(result['acquisition_key'],result['analysis_key']),'keys')
    if idx['state']=='failed':
        need(module.design()[0]==plan and module.inventory()==idx['files'],'failed attempt')
    return dict(panel=root.relative_to(ROOT).as_posix(),receipt=result['preflight_id'],
        plan=result['plan_sha256'],index=file_sha(root/'local/index.json'),files=len(idx['files']),
        receipt_sha=file_sha(root/'preflight.json'),status=idx['state'],start=idx['start'],end=idx['end'])

def score_cubes():
    report=read(D/'conclusion.json')
    records=table(D/'cases.csv')
    summary=[]
    for label,_,_,n in PANELS:
        subset=[r for r in records if r['panel']==label]
        need(len(subset)==n,'count')
        for frame in ('-1','0','1'):
            sel=[r for r in subset if frame=='-1' or frame==r['form']]
            m={arm:np.array([float(x[arm+'_M']) for x in sel]) for arm in ARMS}
            dif=m['1111']-m['0000']
            part=report[label][frame]
            need(abs(part['total']-rms(dif))<1.e-10,'effect')
            for names in ['CUG','ROZ']:
                need(abs(sum(part['paths'][k]['share'] for k in names)-1)<1.e-10,'signed sum')
            for k,r,o in [('U','1101','0010'),('G','1110','0001'),('Z','1100','0011'),('O','1011','0100'),('R','0111','1000')]:
                a=part['paths'][k]
                need(abs(rms(m[r]-m['0000'])-a['rescue'])<1.e-10 and
                     abs(rms(m[o]-m['1111'])-a['only_error'])<1.e-10,'two-way check')
                summary.append(dict(panel=label,form=frame,path=k,total=rms(dif),projection=a['share'],
                    rescue_ratio=a['rescue']/rms(dif),only_ratio=a['only_error']/rms(dif),passed=a['passed']))
    src.write_csv(ROOT/'paths.csv',summary)

def audit_guards(mod):
    # Recompute the threshold and bidirectional hit counts from all saved scalar responses.
    result=read(mod.D/'conclusion.json')
    joint=table(mod.D/'pairs.csv')
    panel=table(mod.D/'cases.csv')[192:]
    row=np.array([2*(i//8)+i%2 for i in range(640)])
    names=table(prev.D/'cases.csv')
    need(len(names)==len(panel)==640 and all(a['noun']==b['noun'] and a['role']==b['role']
        and a['order']==b['order'] for a,b in zip(names,panel,strict=True)),'matched tasks')
    stable=np.array([all(panel[i]['base']=='white' for i in np.flatnonzero(row==j)) for j in range(160)])
    ab=np.array([[int(p['A']),int(p['B'])] for p in joint])
    need(len(ab)==57 and np.all(stable[ab].all(1)==[r['new_white']=='True' for r in joint]),'stable')
    y=np.concatenate((row,row,np.full(640,-1)))
    summary=[]
    with np.load(mod.D/'outputs.npz') as z:
        for f in [0,1]:need(np.array_equal(z[f'square33_{f}'],z[f'b33_product_{f}']**2),'square')
        for method,stats in result['methods'].items():
            outputs=[z[method+'_'+str(f)] for f in [0,1]]
            for key,n in [('old_ok',640),('new_ok',1280),('all_ok',1920)]:
                flags=[]
                for j in range(160):
                    p=y[:n]==j
                    ok=True
                    for v in outputs:
                        column=v[:n,j]
                        minimum=min(column[p])
                        ok=ok and minimum>0 and max(abs(column[~p]))<=minimum/10
                    flags.append(ok)
                good=np.array(flags)
                hit=good[ab].all(1)
                totals=dict(targets=int(sum(flags)),joint=int(sum(hit)),stable=int(sum(hit&stable[ab].all(1))))
                need(totals==stats[key],'selector')
                summary.append(dict(method=method,step=key,**totals))
    src.write_csv(ROOT/'selection.csv',summary)

def cross_check():
    idx=read(ending.D/'conclusion.json')
    rows=table(ending.D/'audit.csv')
    AB=table(fresh.D/'pairs.csv')
    for key,entry in idx['cells'].items():
        for method,obs in entry['methods'].items():
            for group in ['expanded','within']:
                selected=set()
                for f in ['0','1']:
                    valid=set()
                    for rec in rows:
                        if rec['cell']!=key or rec['method']!=method or rec['fit']!=f:continue
                        m=float(rec['m'])
                        h=float(rec['h'])
                        if group=='expanded':h=max(h,float(rec['extra']))
                        if m>0 and h<=m*.1:valid.add(int(rec['target']))
                    selected=valid if f=='0' else selected&valid
                pair_hits=sum(int(x['A']) in selected and int(x['B']) in selected for x in AB)
                need(len(selected)==obs[group]['targets'] and pair_hits==obs[group]['joint'],'pair cutoff')
    # Fit and holdout forms must agree on the physical arm, including new ending rows.
    with np.load(ending.D/'base.npz') as a,np.load(ending.D/'off.npz') as b:
        q=read(ending.D/'questions.json')
        for arr in [a,b]:
            groups=q['design']['choices']
            ids=sum(groups,[])
            for j,g in enumerate(groups):
                cls=np.logaddexp.reduce(arr['raw'].astype(float)[:,[ids.index(k) for k in g]],1)
                need(max(abs(cls-arr['scores'][:,j]))<1e-5,'readout')
        need(np.all(b['product']==0) and len(q['cases'])==320,'off arm')
    need(not (stop.D/'test').exists(),'failed cell still sealed')

def main():
    check_write(ROOT,8*2**30)
    opts=SimpleNamespace(action='verify')
    host.main(opts)
    score_cubes()
    addr.main(opts)
    fresh.main(opts)
    audit_guards(fresh)
    ending.main(opts)
    cross_check()
    runs=[receipt(module) for module in [host,addr,failed,fresh,stop,ending]]
    need([r['status'] for r in runs]==['completed','completed','failed','completed','failed','completed'],'stages')
    stamp=dict(phase=4457,local_only=True,archived=False,same_node=True,runs=runs,
        paths=file_sha(ROOT/'paths.csv'),selectors=file_sha(ROOT/'selection.csv'),verifier=file_sha(Path(__file__)))
    freeze(ROOT/'verification.json',stamp)
    print('verified',file_sha(ROOT/'verification.json'),sum(q.stat().st_size for q in ROOT.rglob('*') if q.is_file()))

if __name__=='__main__':main()
