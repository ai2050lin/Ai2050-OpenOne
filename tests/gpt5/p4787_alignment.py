"""Exploratory lexical timing analysis, restricted to unmodified completed answers.
Each receiver must have both a different object with the same reference and one with a different reference.
No target token itself has entered the model at the time the matching decision is read."""
from p4787_trace import *
def alignment(tag):
    g=table(output(tag));p=R/tag
    with (atlas/f'{tag}_content.csv').open(encoding='utf-8-sig')as f:
        time={(int(e['row']),e['arm']):int(e['decision'])for e in csv.DictReader(f)if e['arm']in ('natural','first')}
    tr=np.load(p/'trace.npz');ix={v:i for i,v in enumerate(tr['keep'])};bank=np.load(p/'lock.npz')
    state={}
    for j in sorted(set(time.values())):
        a=tr['z'+str(j)][2];m=dict(zip(*tr['index'+str(j)]))
        for (i,k),t in time.items():
            if t==j:state[i,k]=a[m[g[i][k]['id']]]
    out=[];z=tr['z0'][2]
    for a,task in enumerate(tasks):
        sub=[i for i,k in time if k=='natural'and rows[i]['task']==a]
        if not sub:continue
        def vectors(role,when):
            u=[ix[v]for v in bank[role][a]]
            def one(k):
                return np.stack([state[i,k][u] if when else z[g[i][k]['seq'],u]for i in sub]).astype(float)
            return cos(one('natural'),one('first'))
        mats={k+str(t):vectors(k,t)for k in ['groups','ctrl']for t in [0,1]}
        eq=np.array([[rows[i]['value']==rows[j]['value']for j in sub]for i in sub])
        def pref(i,k):return g[i][k]['tokens'][:time[i,k]]
        same=np.array([[pref(i,'natural')==pref(j,'first')for j in sub]for i in sub])
        for name,mask in [('equalPrefix',same),('nonemptyEqualPrefix',same&np.array([bool(pref(i,'natural'))for i in sub])[:,None])]:
            pos=mask&eq&~np.eye(len(sub),dtype=bool);neg=mask&~eq
            rec=[]
            for v,i in enumerate(sub):
                if not pos[v].any()or not neg[v].any():continue
                rec.append(dict(row=i,prefix=pref(i,'natural'),same=np.array(sub)[pos[v]].tolist(),other=np.array(sub)[neg[v]].tolist(),
                  **{k:float(x[v,pos[v]].mean()-x[v,neg[v]].mean())for k,x in mats.items()}))
            res={k:float(np.mean([q[k]for q in rec]))if rec else None for k in mats}
            out.append(dict(attr=task,rule=name,n=len(rec),records=rec,**res))
    write(atlas/f'{tag}_alignment.json',out)
    print(tag,[(y['attr'],y['rule'],y['n'],*[round(y[k],3)if y[k]!=None else None for k in ['groups0','groups1','ctrl0','ctrl1']])for y in out])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:alignment(tag)
