"""P4459. Offline check only, read hash manifests and re-evaluate old, forecast and new endpoints."""
from types import SimpleNamespace
import p4459_run as m
import p4459_cube as c
import p4459_hue as h
import p4459_compare as g
import p4459_score as scoring
import p4459_compare_score as gs
from p4459_run import (a,t,ROOT,Path,src,read,need,check_write,digest,file_sha,np,FRAME,audit,rms,validate_plan)
tab=audit.tab

def manifest(mod):
    p=read(mod.ROOT/'plan.json')
    pf=read(mod.PF)
    idx=read(mod.D/'index.json')
    need(validate_plan(p)==(pf['acquisition_key'],pf['analysis_key']) and digest(p)==pf['plan_sha256'],'protocol')
    need(idx['state']=='completed' and idx['run_id'] is None and idx['files']==src.inventory(mod.D),'manifest')
    return dict(panel=mod.ROOT.relative_to(ROOT).as_posix(),start=idx['start'],end=idx['end'],
        plan=digest(p),index=file_sha(mod.D/'index.json'),preflight=pf['preflight_id'],receipt_sha=file_sha(mod.PF),
        files=len(idx['files']),matches=len(pf['matches']),historical=len(pf['historical_matches']))

def readout():
    rows=tab(h.D/'cases.csv')
    hue=read(h.D/'conclusion.json')['cells']
    need(len(rows)==4480,'exposures')
    for key,ref in hue.items():
        unit,mode,frame=key.split('_')
        j=h.UNITS[int(unit)]
        w=[r for r in rows if r['unit']==unit and r['operation']==mode and r['frame']==frame]
        yes=[r for r in w if r['base']==j]
        no=[r for r in w if r['base'] not in (j,'unresolved')]
        need(len(w)==320 and len(yes)==ref['base'] and len(no)==ref['other'],'colours')
        need(sum(r['base']!=r['after'] for r in yes)==ref['lost'] and
            sum(r['base']!=r['after'] for r in no)==ref['other_lost'],'losses')

def paths():
    old=tab(t.D/'pairs.csv')
    cs=tab(c.D/'pairs.csv')
    gs2=tab(g.D/'pairs.csv')
    need(len(cs)==len(old)==len(gs2)==252,'pairs')
    for x,y,z in zip(old,cs,gs2,strict=True):
        for k in ['first','second']:need(x[k]==y[k]==z[k],'id')
        for k,o in c.OLD.items():need(x['D'+o]==y[k],'old')
        for k in g.OLD:need(y[k]==z[k],'new')
        for j,path in enumerate('ROZ'):
            val=0
            for key in c.BITS:
                if key[j]=='1':continue
                twin=key[:j]+'1'+key[j+1:]
                val+=(float(y[twin])-float(y[key]))/(6 if key.count('1')==1 else 3)
            need(abs(float(y[path])-val)<1e-10,'path value')
    summary=[]
    forecast=np.load(m.D/'forecast.npz')
    report=read(c.D/'conclusion.json')['frames']
    extra=read(g.D/'conclusion.json')['frames']
    for key in FRAME:
        refs=[x for x in cs if x['frame']==key]
        more=[x for x in gs2 if x['frame']==key]
        ix=np.array([int(x['index']) for x in refs])
        v=lambda records,k:np.array([float(z[k]) for z in records])
        base=v(refs,'000')
        delta=v(refs,'111')-base
        n=np.linalg.norm(delta)
        row=dict(frame=key,n=len(refs),names=len({x['noun'] for x in refs}))
        for path in 'ROZ':
            share=float(delta@v(refs,path)/n**2)
            need(abs(share-report[key]['D'][path])<1.e-10,'projection')
            row[path]=share
        for arm in ['withZ','sizeZ','shared','two']:
            a1=v(more,arm+'_in')-base
            a2=v(more,arm+'_out')-base
            left=np.linalg.norm(a2)/n
            alone=np.linalg.norm(a1-delta)/n
            ref=extra[key]['methods'][arm]
            need(max(abs(left-ref['rescue']),abs(alone-ref['only']))<1.e-12,'ratios')
            row[arm+'_rescue']=left
            row[arm+'_only']=alone
            if arm=='withZ':
                err=rms(forecast['DwithZ_in'][ix]-base-a1)
                need(abs(err-report[key]['methods'][arm]['forecast'])<1.e-10,'forecast')
                row['forecast_rel']=err/rms(a1)
                # The two checks use the same intervention for both targets. h_A >= m_B,
                # h_B >= m_A; both cannot be <=0.1*m with strictly positive minima.
                # Do not report the mechanical zero in the raw tables as an editing result.
                need(ref['guarded']==0,'shared-mask invariant')
                row['paired_edit']='not_tested_shared_mask'
        summary.append(row)
    forecast.close()
    src.write_csv(ROOT/'paths.csv',summary)

def main():
    args=SimpleNamespace(action='verify')
    check_write(ROOT,6*2**30)
    modules=[m,c,h,g]
    for module in modules:module.main(args)
    # Rebuild all weight-derived features, including 17,408 down-projection columns.
    sel,w=m.basis(m.design()[1])
    need(sel==read(m.D/'selection.json'),'rank')
    with np.load(m.D/'basis.npz') as b:
        need(all(np.array_equal(w[k],b[k]) for k in w),'basis')
    paths()
    readout()
    result=dict(runs=[manifest(z) for z in modules],script=file_sha(Path(__file__)),
            invalid_as_edit_rate='guarded in arms.csv uses a single untargeted perturbation. Joint success is structurally impossible.',
            table=file_sha(ROOT/'paths.csv'),origin=m.PARENT,scope='Same node. Exposed. No server archive or registration.')
    a.freeze(ROOT/'verification.json',result)
    print('verified',file_sha(ROOT/'verification.json'))

if __name__=='__main__':main()
