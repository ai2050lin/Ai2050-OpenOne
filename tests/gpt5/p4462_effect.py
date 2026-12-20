"""P4462. Paired donor errors, colour competition and conditional suffix effects."""
from p4462_path import (np,D,src,read,need,f64,margin,color,rms,ARMS,CLAMP,NINE,WHITE,START,e)

def evaluate(q):
    codes=ARMS+[k+str(i) for k in CLAMP for i in range(35,40)]
    val={}
    for code in codes:
        with np.load(D/(code+'_logits.npz')) as f:
            raw=f['raw'].astype(float)
            s=f['scores']
        y,cols=e.maxima(raw,q)
        m=e.gap(y)
        need(np.array_equal(m,margin(raw,q)) and np.isfinite(s).all() and np.isfinite(y).all() and
            (s[:,13]>=y.max(1)).all(),'scores')
        for j,p in enumerate(np.split(raw,np.cumsum([len(g) for g in q['design']['choices']])[:-1],axis=1)):
            need(max(abs(np.logaddexp.reduce(p,1)-s[:,j]))<1e-5,'logsumexp')
        rival=e.rival(y)
        c=y[np.arange(len(y)),rival]
        unique=np.sum(np.delete(y,WHITE,axis=1)==c[:,None],axis=1)==1
        val[code]=dict(raw=raw,y=y,V=e.center(y),M=m,W=y[:,WHITE],C=c,rival=rival,u=unique,
            white=color(s,q)==WHITE,tie=s[:,13]==s[:,14],top=s[:,11].astype(int))
    return val

def relative(a,b):return rms(a)/rms(b) if rms(b)>0 else None

def score(q,sel):
    need(q==read(D/'questions.json') and sel==read(D/'split.json'),'data')
    with np.load(D/'native.npz') as f:z=f64(f['z'])
    ix=np.array(sel['indices'])
    rows=q['cases']
    val=evaluate(q)
    b=val['base']
    with np.load(e.D/'data.npz') as f:need(np.array_equal(b['y'],f['values'][ix]),'CPU anchor')
    labels=q['design']['colors']
    arms=list(val)
    groups=[]
    examples=[]
    pair_rows=[]
    pos=0
    for tag,pairs in sel['groups'].items():
        for frame in START:
            a=np.arange(pos,pos+len(pairs)*4).reshape(-1,4)
            pos+=a.size
            keep=b['white'][a].all(1)
            equal=np.array([all(len(rows[i]['ids'])==len(rows[i^1]['ids']) for i in r) for r in a])
            for p,indices in enumerate(a):
                for i in indices:
                    j=i^1
                    row=dict(group=tag,frame=frame,pair=p,order=rows[i]['order'],role=rows[i]['role'],
                        recipient=rows[i]['noun'],donor=rows[j]['noun'],first=rows[i]['case_id'],second=rows[j]['case_id'],
                        kept=bool(keep[p]),equal=bool(equal[p]),z=float(z[i,-1]),target_z=float(z[j,-1]),
                        target=float(b['M'][j]),target_rival=labels[b['rival'][j]])
                    for code,v in val.items():
                        row[code]=float(v['M'][i])
                        row[code+'_white']=bool(v['white'][i])
                        row[code+'_rival']=labels[v['rival'][i]] if v['u'][i] else 'tie'
                        row[code+'_W']=float(v['W'][i])
                        row[code+'_C']=float(v['C'][i])
                    examples.append(row)
                for code,v in val.items():
                    pair_rows.append(dict(group=tag,frame=frame,pair=p,arm=code,kept=bool(keep[p]),equal=bool(equal[p]),
                      loss=int(np.sum(b['white'][indices]&~v['white'][indices])),
                      both_orders_protected=bool(keep[p] and v['white'][indices].all()),
                      max_shift=float(abs(v['M'][indices]-b['M'][indices]).max())))
            for kind,ok in [('all',np.ones(len(pairs),bool)),('kept',keep),('equal',equal)]:
                if not ok.any():continue
                i=a[ok].ravel()
                j=i^1
                dm=b['M'][j]-b['M'][i]
                dv=b['V'][j]-b['V'][i]
                dz=z[j,-1]-z[i,-1]
                count=len(set(rows[k]['noun'] for k in i))
                for code,v in val.items():
                    shift=v['M'][i]-b['M'][i]
                    vv=v['V'][i]-b['V'][i]
                    oracle=np.zeros_like(vv)
                    oracle[:,WHITE]=shift
                    oracle=e.center(oracle)
                    wr=relative(shift-dm,dm)
                    cr=relative(vv-dv,dv)
                    loss=(b['white'][i]&~v['white'][i])
                    hit=bool(wr is not None and cr is not None and wr<=.25 and cr<=.25)
                    large=bool(rms(shift)>=max(.25,.1*rms(dm)))
                    unique=b['u'][i]&v['u'][i]
                    code0=code.rstrip('0123456789')
                    free=val[code0]['M'][i]-b['M'][i]
                    groups.append(dict(group=tag,frame=frame,subset=kind,arm=code,pairs=len(i)//4,names=count,n=len(i),
                        donor=rms(dm),z=rms(dz),delta=rms(shift),ratio=relative(shift,dm),max_delta=float(abs(shift).max()),
                        error=rms(shift-dm),relative=wr,vector=cr,align=float(shift@dm/(dm@dm)) if dm@dm>0 else None,
                        sign=int(np.sum(shift*dm>0)),nonzero=int(np.sum(dm!=0)),ties=int(v['tie'][i].sum()),
                        signed_z=float(shift@dz/(dz@dz)) if dz@dz>0 else None,
                        white=rms(v['W'][i]-b['W'][i]),other=rms(v['C'][i]-b['C'][i]),
                        white_center=rms(vv[:,WHITE]),other_center=rms(vv[:,WHITE]-shift),
                        oracle_error=rms(vv-oracle),vector_change=rms(vv),free_change=rms(free),
                        reaction=rms(free-shift),white_loss=int(loss.sum()),pairs_lost=int(loss.reshape(-1,4).any(1).sum()),
                        white_before=int(b['white'][i].sum()),rival_change=int((unique&(v['rival'][i]!=b['rival'][i])).sum()),
                        unique=int(unique.sum()),equal_margin=int((dm==0).sum()),amplitude=large,match=hit,
                        passes=bool(hit and (kind!='kept' or not loss.any()) and len(i)>=60 and count>=12)))
    need(pos==1840 and len(examples)==pos,'coverage')
    src.write_csv(D/'groups.csv',groups)
    def primary(k):return [r for r in groups if r['arm']==k and r['group']!='demo' and r['subset']!='equal']
    need(all(len(primary(k))==16 for k in ARMS),'groups')
    report=dict(unique_prompts=len(set(ix)),n=len(ix),positive=sum(r['match'] for r in primary('all')),
        matched={k:sum(r['match'] for r in primary(k)) for k in ARMS},
        passed={k:sum(r['passes'] for r in primary(k)) for k in ARMS},
        modulated={k:sum(r['amplitude'] for r in primary(k)) for k in ARMS},out_of=16)
    report['joint']=bool(report['positive']==16 and report['passed']['unit']==16)
    return report,examples,pair_rows
