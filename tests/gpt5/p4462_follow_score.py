"""P4462 controlled response to B34 final-position products."""
from p4462_follow import (np,D,src,read,need,ARMS,u,e,rms,color,margin,START,WHITE)

def load(q,key):
    ref=dict(base='base',unit_free='unit',control_free='control',unit_both='unit35')
    path=u.D/(ref[key]+'_logits.npz') if key in ref else D/(key+'_logits.npz')
    with np.load(path) as f:raw,s=f['raw'].astype(float),f['scores']
    need(np.isfinite(raw).all() and np.isfinite(s).all() and (s[:,13]>=raw.max(1)).all(),'logits')
    for j,part in enumerate(np.split(raw,np.cumsum([len(g) for g in q['design']['choices']])[:-1],1)):
        need(max(abs(np.logaddexp.reduce(part,1)-s[:,j]))<1e-5,'token')
    return margin(raw,q),color(s,q)==WHITE,s[:,13]==s[:,14]

def score(q,sel):
    m={}; white={}; tie={}
    for key in ARMS:m[key],white[key],tie[key]=load(q,key)
    rows=e.r.verify.tab(u.D/'cases.csv')
    table=[]; summaries=[]; tests=[]
    for i,row in enumerate(rows):
        v={k:row[k] for k in ['group','frame','pair','order','role','recipient','donor','first','second','kept','equal']}
        for code in ARMS:
            v[code]=float(m[code][i])
            v[code+'_white']=bool(white[code][i])
        table.append(v)
    kept=np.repeat(white['base'].reshape(-1,4).all(1),4)
    need(np.array_equal(kept,[v['kept']=='True' for v in rows]) and len(rows)==1840,'retained')
    for group in ['fixed','random','pool']:
        for frame in (START if group!='pool' else ['all']):
            select=np.array([v['group']!='demo' if group=='pool' else
                v['group']==group and v['frame']==frame for v in rows])
            for kind,mask in [('all',select),('kept',select&kept)]:
                ix=np.flatnonzero(mask)
                names=len({rows[i]['recipient'] for i in ix})
                for k in ['unit','control']:
                    def delta(t):return m[t][ix]-m['base'][ix]
                    free=k+'_free'
                    d=delta(k+'_both')
                    f=delta(free)
                    react=d-f
                    ss=react@react
                    per={}
                    for code in ARMS:
                        if not code.startswith(k+'_'):continue
                        v=delta(code)
                        change=v-f
                        loses=white['base'][ix]&~white[code][ix]
                        info=dict(group=group,frame=frame,subset=kind,arm=code,n=len(ix),pairs=len(ix)//4,names=names,
                          direct=rms(d),free=rms(f),effect=rms(v),reaction=rms(react),vs_free=rms(change),
                          reversal=float(change@react/ss) if ss else None,
                          losses=int(loses.sum()),lost_pairs=int(loses.reshape(-1,4).any(1).sum()),
                          extra=int((loses&white[free][ix]).sum()),
                          recovered=int((white['base'][ix]&~white[free][ix]&white[code][ix]).sum()),
                          ties=int(tie[code][ix].sum()))
                        summaries.append(info)
                        per[code.split('_')[1]]=info
                    if k=='unit' and kind=='kept':
                        def get(tag):return per[tag]['reversal']
                        ok=bool(rms(react)>=.25 and len(ix)>=60 and names>=12)
                        tests.append(dict(group=group,frame=frame,power=ok,
                            stack=bool(ok and get('mlp')>=.75 and abs(get('att'))<=.25),
                            single=bool(ok and get('m36')>=.2 and abs(get('a36'))<=.1),
                            extra=per['m36']['losses']-per['free']['losses']))
    src.write_csv(D/'groups.csv',summaries)
    need(len(tests)==9 and tests[-1]['group']=='pool','criteria')
    return dict(tests=tests,stack=all(v['stack'] for v in tests[:-1]),
        single=all(v['single'] for v in tests[:-1]) and tests[-1]['extra']>0),table,tests
