"""Read-only P4454 result audit, plus descriptive local tables. No model required."""
import csv,io,json
from p4454_contract import (BASE,OUT,DEST,PF,CODE,TARGET,ARMS,cap,np,read,need,check_write,freeze,file_sha,Path)
import p4454_run as run
from p4454_metrics import hue


def export(name,rows):
    s=io.StringIO(newline='')
    writer=csv.DictWriter(s,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    data=s.getvalue().encode('utf-8-sig')
    path=OUT/name
    if not path.exists():
        with path.open('xb') as f:f.write(data)
    need(path.read_bytes()==data,'CSV '+name)
    return dict(rows=len(rows),sha256=file_sha(path))


def direction(y,p):
    actual=y-y.mean()
    direct=p-p.mean()
    den=np.linalg.norm(actual)*np.linalg.norm(direct)
    return dict(n=len(y),correlation=float(actual@direct/den) if den else None,
                rmse=float(np.mean((y-p)**2)**0.5),zero_rmse=float(np.mean(y**2)**0.5),
                centered_rmse=float(np.mean((actual-direct)**2)**0.5),
                max_error=float(np.max(abs(y-p))))


def report():
    check_write(OUT,16*2**20)
    q=run.reviewed(read(PF)['preflight_id'])
    run.verify(q)
    summary=read(DEST/'conclusion.json')
    rows=q['cases']
    colours=q['design']['colors']
    tokens=q['design']['choices']
    ids=[v for x in tokens for v in x]
    diff=[ids.index(i) for i in (1151,5782)]
    n=len(rows)
    with np.load(DEST/'natural_b34.npz',allow_pickle=False) as f:
        z=cap.as_float(f['product'][0,:,TARGET]).astype(float)
    with np.load(DEST/'natural_b39.npz',allow_pickle=False) as f:
        h=cap.as_float(f['output'][0]).astype(float)
    inv=1/np.sqrt((h*h).mean(1)+1e-6)
    with np.load(DEST/'columns.npz',allow_pickle=False) as f:
        gamma=cap.as_float(f['gamma']).astype(float)
        rw=cap.as_float(f['redwhite']).astype(float)
        column=cap.as_float(f['down'][:,f['ids'].tolist().index(TARGET)]).astype(float)
    coeff=float(((rw[0]-rw[1])*gamma)@column)
    pred=-z*coeff*inv
    allscores=[]
    gaps=[]
    for arm in ARMS:
        with np.load(DEST/(arm+'.npz'),allow_pickle=False) as f:
            a=f['scores']
            v=f['raw'].astype(float)
            need(v.shape==(416,48) and a.shape==(416,16),'shape')
            for j,bundle in enumerate(tokens):
                group=np.logaddexp.reduce(v[:,[ids.index(i) for i in bundle]],axis=1)
                need(max(abs(group-a[:,j]))<1e-5,'group reconstruction')
            for j in [0,1]:
                for i,tok in enumerate(a[:,11+j]):
                    if tok in ids:need(v[i,ids.index(tok)]==a[i,13+j],'top logit')
            allscores.append(a)
            gaps.append(v[:,diff[0]]-v[:,diff[1]])
    scores=np.stack(allscores)
    gaps=np.stack(gaps)
    need(ARMS[:4]==['base','sham','off','half'],'order')
    y=gaps[2]-gaps[0]
    em=np.array([hue(a,tokens) for a in scores])
    tops=np.where(scores[:,:,13]>scores[:,:,14],scores[:,:,11],-1).astype(int)
    gt=np.array([r['gold'] for r in rows])
    def label(k):
        return colours[int(k)] if k>=0 else 'unscored'
    def show(j,i):
        return label(em[j,i]) if em[j,i]>=0 else ('tie' if tops[j,i]<0 else 'noncolour')
    def metadata(r):
        return dict(case_id=r['case_id'],item=r['item'],noun=r['noun'],genus=r['genus'],stage=r['stage'],
            frame=r['form'],phrase_id=r.get('role_form',r['form']),order=r['order'],role=r['role'],part=r['phrase'])
    pairs=[]
    for i,r in enumerate(rows):
        row=dict(**metadata(r),gold=label(r['gold']),z9998=z[i],direct_off=pred[i],actual_off=y[i])
        for j,name in enumerate(ARMS[:10]):
            row[name+'_answer']=show(j,i)
            row[name+'_token']=tops[j,i]
            row[name+'_red_minus_white']=gaps[j,i]
        pairs.append(row)
    tables={'cases.csv':export('cases.csv',pairs)}
    lines=[]
    for key,value in summary['cases'].items():
        i,j,l,m=value['rows']
        need((gaps[:,i]-gaps[:,j]-gaps[:,l]+gaps[:,m]).tolist()==[value['I'][a] for a in ARMS],'gap contrast')
        change=pred[i]-pred[j]-pred[l]+pred[m]
        lines.append(dict(key=key,A=rows[i]['noun'],B=rows[l]['noun'],**{k:v for k,v in value.items() if k not in ('rows','I')},
            predicted_change=change,observed_change=value['I']['off']-value['I']['base'],
            **{'I_'+a:value['I'][a] for a in ARMS}))
    tables['contrasts.csv']=export('contrasts.csv',lines)
    counts=[]
    for key,conditions in summary['counts'].items():
        for arm,stats in conditions.items():
            counts.append(dict(frame_phrase_order=key,arm=arm,**stats))
    tables['conditions.csv']=export('conditions.csv',counts)
    descriptive={}
    def count(ix):
        ix=np.asarray(ix)
        if not len(ix):return dict(rows=0)
        def estimate(j):
            now=em[j,ix]==gt[ix]
            was=em[0,ix]==gt[ix]
            need(min(gt[ix])>=0,'reference')
            top_change=tops[j,ix]!=tops[0,ix]
            return dict(correct=int(now.sum()),lost=int((was&~now).sum()),gained=int((~was&now).sum()),
                        top_changed=int(top_change.sum()),hue=int((em[j,ix]>=0).sum()),
                        tie=int((tops[j,ix]<0).sum()),wins_red=int((em[j,ix]==colours.index('red')).sum()))
        return dict(rows=len(ix),predicted=direction(y[ix],pred[ix]),mean_off=float(y[ix].mean()),
                    positive=int((y[ix]>0).sum()),negative=int((y[ix]<0).sum()),
                    arms={arm:estimate(j) for j,arm in enumerate(ARMS)})
    for f in range(2):
        for t in range(2):
            ix=[i for i,r in enumerate(rows) if r['form']==f and r.get('role_form',r['form'])==t and gt[i]>=0]
            need(len(ix)==80,'condition')
            descriptive[str(f)+str(t)]=dict(all=count(ix),
                distinct=count([i for i in ix if rows[i]['stage']=='distinct']),
                outside_focal_genera=count([i for i in ix if rows[i]['genus'] not in {'Citrullus','Dimocarpus','Malus','Fragaria'}]),
                red=count([i for i in ix if label(gt[i])=='red']),
                other=count([i for i in ix if label(gt[i])!='red']))
    proof=dict(scope=caution(),index_sha=file_sha(DEST/'index.json'),tables=tables,
        raw_coefficient=coeff,sections=descriptive,script_hash=file_sha(Path(__file__).resolve()),
        engineering_hash=file_sha(OUT/'checks.log'),engineering_script=file_sha(Path(__file__).parent/'test_p4454_causal.py'))
    freeze(OUT/'audit.json',proof)
    print(summary['primary'],summary['passed'],coeff)


def caution():
    return ('Secondary tables on the same material. Equal-frame instruction and wording confounds remain. '
            'Direct frozen-output projection uses the baseline final inverse RMS, no adjusted labels or future intervention scores. '
            'An off effect on one position is not evidence of a persistent edit.')


if __name__=='__main__':report()
