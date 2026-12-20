"""Single-unit effects at two fixed backgrounds. Carry both the all-row margin and part-specific gap."""
from p4460_single import (D,t,r,a,m,g,read,src,np,f64,rms,cap,margin,color,FRAME,PANELS,ARMS,OLD,
   NINE,need,load_data)
from p4460_path_score import estimate
from p4460_score import observed

def score(q,sel):
    need(read(D/'questions.json')==q and read(D/'selection.json')==sel,'frozen')
    x,y=m.base(q)
    ids=sum(q['design']['choices'],[])
    details=[{k:v[k] for k in ('noun','role','form','order','case_id')} for v in q['cases']]
    with np.load(r.D/'predictions.npz') as f:
        pair=[{k:f[k] for k in ['up','gate']},observed()]
    M,G,Y={},{},{}
    for code in ARMS:
        trial=[load_data(p,code) for p in PANELS]
        if code not in OLD:
            j=NINE.index(sel[code[0]])
            full=int(code.endswith('o'))
            for col,key in enumerate(['up','gate'],1):
                ref=pair[full][key].copy()
                ref[:,j]=pair[int(code[col])][key][:,j]
                need(np.array_equal(ref,f64(np.concatenate([v[key] for v in trial]))),'hybrid')
            for v in trial:
                need(np.array_equal(cap.to_bits(cap.as_float(v['up'])*cap.as_float(v['gate'])),v['product']),'product')
        raw=np.concatenate([v['raw'] for v in trial]).astype(float)
        s=np.concatenate([v['scores'] for v in trial])
        need(all(v['states'].shape==(6,p[-1],5120) for v,p in zip(trial,PANELS)),'states')
        need(np.isfinite(s).all() and np.all(s[:,13]>=raw.max(1)),'output')
        for j,group in enumerate(q['design']['choices']):
            need(max(abs(np.logaddexp.reduce(raw[:,[ids.index(i) for i in group]],1)-s[:,j]))<1e-5,'raw')
        Y[code]=color(s,q)
        M[code]=margin(raw,q)
        G[code]=m.gaps(raw,q,y)
        if code=='base':need(np.array_equal(x,raw) and np.array_equal(y,Y[code]),'base')
        for i,v in enumerate(details):
            h=Y[code][i]
            v[code+'_M']=float(M[code][i])
            v[code+'_answer']=q['design']['colors'][h] if h>=0 else 'tie' if s[i,13]==s[i,14] else 'noncolour'
    valid=m.valid_pairs(y)
    rng=np.random.default_rng(4461)
    rows=[]
    summary=[]
    for key,ix in FRAME.items():
        ii=ix[::2]//2
        j=ii[valid[ii]]
        for jj in j:
            rows.append(dict(frame=key,noun=details[jj*2]['noun'],index=int(jj),**{k:G[k][jj] for k in ARMS}))
        for kind,table,idx in [('D',G,j),('M',M,ix)]:
            names,groups=np.unique([details[int(i)*(2 if kind=='D' else 1)]['noun'] for i in idx],return_inverse=True)
            counts=rng.multinomial(len(names),[1/len(names)]*len(names),2000)[:,groups]
            ok=kind=='M' or min((idx%2==b).sum() for b in [0,1])>=10
            def run(k,mode,base,full,up,gate):
                d,u,b=[table[o][idx]-table[base][idx] for o in [full,up,gate]]
                common=dict(frame=key,metric=kind,unit=sel[k],condition=mode,n=len(idx),names=len(names),total=rms(d))
                outcome=estimate(d,u,b,counts) if rms(d)>0 else {}
                if kind=='M':
                    common.update(changes=int((Y[full][ix]!=Y[base][ix]).sum()),
                      up_matches=int(((Y[full][ix]!=Y[base][ix])&(Y[full][ix]==Y[up][ix])).sum()),
                      gate_matches=int(((Y[full][ix]!=Y[base][ix])&(Y[full][ix]==Y[gate][ix])).sum()))
                else:common.update(changes=None,up_matches=None,gate_matches=None)
                summary.append(dict(**common,**outcome,passed=bool(ok and rms(d)>=.25 and max(outcome['only'],outcome['rescue'])<=.5)))
            for k in 'ZC':
                run(k,'alone','base',k+'11',k+'10',k+'01')
                run(k,'with8',k+'00o','full',k+'10o',k+'01o')
                run(k,'vs9','base','full',k+'11',k+'00o')
    need(len(rows)==252 and len(summary)==60,'coverage')
    for v in summary:need('ci' in v,'undefined ratio')
    src.write_csv(D/'effects.csv',[{k:x for k,x in v.items() if k!='ci'} for v in summary])
    def passed(metric,unit,group):
        return all(v['passed'] for v in summary if v['frame']!='S' and v['metric']==metric and
                   v['unit']==unit and (v['condition']=='vs9')==group)
    return dict(M=passed('M',9998,False),D=passed('D',9998,False),vs9=passed('D',9998,True),effects=summary),details,rows
