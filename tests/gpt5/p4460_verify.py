"""Local P4460 replay from sealed files, with separate tabular and per-endpoint cross-checks. CPU only."""
from types import SimpleNamespace
import p4460_run as r
import p4460_path as h
import p4460_address as z
import p4460_single as u
from p4460_run import (np,ROOT,a,verify,src,g,FRAME,need,read,file_sha,digest,validate_plan,check_write,Path)
tab=verify.tab

def receipt(mod):
    p=read(mod.ROOT/'plan.json')
    pf=read(mod.PF)
    i=read(mod.D/'index.json')
    need(digest(p)==pf['plan_sha256'] and validate_plan(p)==(pf['acquisition_key'],pf['analysis_key']),'plan')
    need(i['state']=='completed' and i['run_id'] is None and i['files']==src.inventory(mod.D),'files')
    if mod in (h,u):
        run=read(mod.D/'runtime.json')
        need(run['plan']==file_sha(mod.PLAN) and run['receipt']==file_sha(mod.PF),'GPU')
        need(run['snapshot']==read(mod.D/'questions.json')['snapshot'],'snapshot')
    return dict(module=mod.__name__,folder=mod.D.relative_to(ROOT).as_posix(),plan=digest(p),receipt=file_sha(mod.PF),
      id=pf['preflight_id'],start=i['start'],end=i['end'],index=file_sha(mod.D/'index.json'),
      nfiles=len(i['files']),matches=len(pf['matches']),historical=len(pf['historical_matches']))

def close(x,y):
    need(bool(np.isclose(x,y,rtol=1e-11,atol=1e-11)),str((x,y)))

def ratio(x,y):return float(np.linalg.norm(x)/np.linalg.norm(y))

def byframe():
    older=tab(g.D/'pairs.csv')
    main=tab(h.D/'pairs.csv')
    units=tab(u.D/'pairs.csv')
    need(len(main)==len(older)==len(units)==252,'length')
    for i,j,k in zip(older,main,units,strict=True):
        for col in ['frame','noun','index']:need(i[col]==j[col]==k[col],'key')
        for col in ['first','second']:need(i[col]==j[col],'case')
        for x,y in [('000','base'),('shared_in','full')]:
            need(float(i[x])==float(j[y])==float(k[y]),'endpoint')
    obs=tab(u.D/'cases.csv')
    data=tab(h.D/'cases.csv')
    need(len(obs)==len(data)==1600,'cases')
    for i,j in zip(obs,data,strict=True):
        for col in ['case_id','base_M','base_answer','full_M','full_answer']:need(i[col]==j[col],'replay')
    effect=read(u.D/'conclusion.json')['effects']
    result=[]
    def series(cases,col):return np.array([float(row[col]) for row in cases])
    for key,ix in FRAME.items():
        pairs=[v for v in main if v['frame']==key]
        singles=[v for v in units if v['frame']==key]
        old=series(pairs,'base')
        diff={k:series(pairs,k)-old for k in h.ARMS}
        f=diff['full']
        a0=read(r.D/'conclusion.json')['frames'][key]['tests']['full']
        b=read(h.D/'conclusion.json')['frames'][key]
        need(len(pairs)==b['eligible']==a0['n'],'count')
        for method,only,other in [('projection','up','gate'),('sparse','top','rest')]:
            close(ratio(f-diff[only],f),b[method]['only'])
            close(ratio(diff[other],f),b[method]['rescue'])
            close(.5*(1+((diff[only]-diff[other])@f)/(f@f)),b[method]['share'])
        for k in h.ARMS[1:]:
            info=b['methods'][k]
            close(ratio(f-diff[k],f),info['actual_vs_full'])
            err=(series(data,k+'_M')-series(data,'base_M')-series(data,k+'_pred_shift'))[ix]
            close(abs(err).max(),info['max_M_error'])
            close(np.linalg.norm(err)/np.sqrt(len(err)),info['M_error'])
        small={}
        for row in effect:
            if row['frame']!=key:continue
            k='Z' if row['unit']==9998 else 'C'
            arms={'alone':['base',k+'11',k+'10',k+'01'],'with8':[k+'00o','full',k+'10o',k+'01o'],
                  'vs9':['base','full',k+'11',k+'00o']}[row['condition']]
            orig,all0,up,gate=[series(singles,n) if row['metric']=='D' else series(obs,n+'_M')[ix] for n in arms]
            close(ratio(all0-up,all0-orig),row['only'])
            close(ratio(gate-orig,all0-orig),row['rescue'])
            if k=='Z':
                for v in ['total','only','rescue','share']:
                    small['Z_'+row['metric']+'_'+row['condition']+'_'+v]=row[v]
        result.append(dict(frame=key,n=len(pairs),names=b['names'],z=a0['z_error']/a0['z_total'],
           D=a0['D_error']/a0['D_total'],paired=a0['paired_error']/a0['paired_total'],worst=a0['max_M_error'],
           up=b['projection']['only'],restore=b['projection']['rescue'],gate=b['methods']['gate']['actual_vs_full'],
           top=b['sparse']['only'],other=b['sparse']['rescue'],**small))
    return result

def guards():
    # Compute worst interference again, deriving identity from noun and part instead of numeric offsets.
    cases=a.rows()
    pairs=a.frozen.read_pairs()
    targets=np.unique(pairs)
    tabular=tab(z.D/'cases.csv')
    joint=tab(z.D/'pairs.csv')
    stats=read(z.D/'conclusion.json')['groups']
    need(len(tabular)==35*41 and len(joint)==35*57 and len(stats)==35,'address coverage')
    masks=dict(train=np.arange(640),old=np.r_[0:640,1600:1792,2080:2336],all=np.arange(2336))
    for key in ('A','B','S'):
        masks[key]=np.r_[masks['old'],a.INDICES[key],a.PILOT[key]]
    masks['long']=np.union1d(masks['A'],masks['B'])
    result={}
    for method in z.METHODS:
        with np.load(z.D/(method+'.npz')) as f:
            need(np.array_equal(f['targets'],targets),'ids')
            data={k:f[k] for k in ('bf_score','bf_norm','float_score','float_norm')}
        for panel,ix in masks.items():
            def pick(v):return v['panel']==panel and v['method']==method
            detail={int(v['target']):v for v in tabular if pick(v)}
            flags={}
            for col,num in enumerate(targets):
                row=detail[num]
                selected=np.array([cases[i]['noun']==row['noun'] and int(cases[i]['role'])==int(row['role']) for i in ix])
                need(np.array_equal(selected,a.T[ix]==num),'endpoint identity')
                flags[num]=True
                for dtype in ['float','bf']:
                    score=data[dtype+'_score'][ix,col]
                    norm=data[dtype+'_norm'][ix,col]
                    low=min(score[selected])
                    worst=max(abs(score[~selected]))
                    close(low,float(row[dtype+'_min']))
                    close(worst,float(row[dtype+'_worst']))
                    ok=low>=2 and worst<=.1*low and 0<min(norm[selected]) and max(norm[~selected])<=.1*min(norm[selected])
                    need(bool(ok)==(row[dtype+'_strict']=='True'),'strict')
                    flags[num]=flags[num] and ok
            count=0
            for (i,j),v in zip(pairs,filter(pick,joint),strict=True):
                ok=flags[i] and flags[j]
                need((int(v['A']),int(v['B']))==(i,j) and (v['joint']=='True')==bool(ok),'both')
                count+=int(ok)
            need([v['joint'] for v in stats if pick(v)]==[count],'pair totals')
            result[method+'_'+panel]=count
    need(all(v['joint']==v['bf_score']==v['float_score']==0 for v in stats if v['method']=='uniform'),'uniform')
    return result

def main():
    check_write(ROOT,5*2**30)
    runs=[]
    for mod in (r,h,z,u):
        print('Rebuilding',mod.__name__,flush=True)
        mod.main(SimpleNamespace(action='verify'))
        runs.append(receipt(mod))
    need(runs[0]['end']<runs[1]['start'] and runs[1]['end']<runs[3]['start'],'chronology')
    result=byframe()
    checks=guards()
    src.write_csv(ROOT/'summary.csv',result)
    record=dict(runs=runs,summary=file_sha(ROOT/'summary.csv'),address=checks,
         prior=r.PARENT,location='same host, read-only preflight, no registration or upload',verifier=file_sha(Path(__file__)))
    a.freeze(ROOT/'verification.json',record)
    print('P4460 local',file_sha(ROOT/'verification.json'),flush=True)

if __name__=='__main__':main()
