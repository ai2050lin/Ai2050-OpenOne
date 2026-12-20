"""Same-item, same-order and ordered-answer overlap. Archived outcomes used for scoring only."""
from itertools import combinations
from p4459_run import (t,a,D,FRAME,PANELS,src,read,need,rms,margin,np,gaps,valid_pairs,audit)

def effects(values):
    return (values['111']-values['000'],.5*((values['111']-values['110'])+(values['001']-values['000'])))

def stats(total,z,ix,names):
    v=total[ix]
    d=z[ix]
    n=len(ix)
    return dict(n=n,names=len(set(names[ix])),rms=rms(v) if n else None,
        share=float(v@d/(v@v)) if n and (v@v)>0 else None,zrms=rms(d) if n else None)

def align(q,d,values):
    y=d['y']
    keep=valid_pairs(y)
    h=np.linalg.norm(d['norm'].reshape(-1,2),axis=1)
    u,z=effects(values)
    names=np.array([r['noun'] for r in q['cases'][::2]])
    gap=d['D000']
    groups=[]
    rows=[]
    def similar(x,y):
        return (np.maximum(x,y)<=1.5*np.minimum(x,y))&(np.minimum(x,y)>0)
    for f,g in combinations(FRAME,2):
        i,j=[FRAME[k][::2]//2 for k in (f,g)]
        need(np.array_equal(names[i],names[j]),'names')
        valid=keep[i]&keep[j]
        same=valid&(y[2*i]==y[2*j])&(y[2*i+1]==y[2*j+1])
        close=same&similar(h[i],h[j])&similar(gap[i],gap[j])
        for group,mask in [('both',valid),('same',same),('close',close)]:
            ii,jj=i[mask],j[mask]
            l=stats(u,z,ii,names)
            r=stats(u,z,jj,names)
            groups.append(dict(first=f,second=g,match=group,pairs=l['n'],names=l['names'],enough=l['names']>=20,
                left_rms=l['rms'],right_rms=r['rms'],left_share=l['share'],right_share=r['share'],
                left_z=l['zrms'],right_z=r['zrms']))
        for k in np.flatnonzero(same):
            m,n=i[k],j[k]
            rows.append(dict(first=f,second=g,noun=names[m],order=q['cases'][2*m]['order'],close=bool(close[k]),
                outer=q['design']['colors'][y[2*m]],inner=q['design']['colors'][y[2*m+1]],
                m=int(m),n=int(n),gap1=gap[m],gap2=gap[n],size1=h[m],size2=h[n],effect1=u[m],effect2=u[n],
                z1=z[m],z2=z[n]))
    src.write_csv(D/'matches.csv',rows)
    return groups

def differential(v,ix):
    # Frozen pair endpoints map to 80 names, both NP and PN orders. No cherry-picking stable examples.
    ab=a.frozen.read_pairs()
    return v[ix].reshape(80,2,2).transpose(0,2,1).reshape(160,2)[ab[:,0]]-v[ix].reshape(80,2,2).transpose(0,2,1).reshape(160,2)[ab[:,1]]

def errors(guess,target):
    return dict(rmse=rms(guess-target),sign=float((guess*target>0).sum()/max(1,(target!=0).sum())),
                max_error=float(max(abs(guess-target))))

def score(q,d,sel):
    y=d['y']
    keep=valid_pairs(y)
    actual={}
    m={}
    for key,old in [('000','00'),('111','11'),('110','10'),('001','01')]:
        vals=np.concatenate([t.load_data(p,old)['raw'] for p in PANELS]).astype(float)
        m[key]=margin(vals,q)
        actual[key]=gaps(vals,q,y)
    need(np.array_equal(actual['000'],d['D000']) and np.array_equal(m['000'],d['M000']),'baseline')
    groups=align(q,d,actual)
    full=actual['111']-actual['000']
    change=m['111']-m['000']
    report={}
    table=[]
    for f,ix in FRAME.items():
        subset=ix[::2]//2
        test=subset[keep[subset]]
        scores={}
        for k in ['000','uniform','uniformZ','001','first_in','sixteen_in','size_in','withZ_in','100','010','011','110','111']:
            est=d['D'+k]-actual['000']
            white=d['M'+k]-m['000']
            scores[k]=dict(**errors(est[test],full[test]),white=rms((white-change)[ix]),
                paired=rms(differential(white-change,ix)),worst=float(max(abs((white-change)[ix]))))
        scale=min(scores[k]['rmse'] for k in ('000','001','uniform'))
        report[f]=dict(n=len(test),scores=scores,passed=bool(scores['111']['rmse']<=.9*scale))
        for i in ix:
            r=q['cases'][i]
            table.append(dict(frame=f,case_id=r['case_id'],noun=r['noun'],order=r['order'],role=r['role'],
                answer=q['design']['colors'][y[i]] if y[i]>=0 else 'unresolved',change=change[i],
                projected=d['M111'][i]-m['000'][i],z=d['M001'][i]-m['000'][i],r=d['M100'][i]-m['000'][i],
                other=d['M010'][i]-m['000'][i],sixteen=d['Msixteen_in'][i]-m['000'][i]))
    return dict(selection=sel,round_rms=rms(d['rounding']),frames=report,passed=all(report[k]['passed']
        for k in ['old0','old1','A','B'])),table,groups
