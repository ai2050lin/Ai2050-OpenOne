"""Exploratory only. Apply the already frozen mixture rule to R versus joint."""
from p4680_metrics import *
for tag in models:
    rows,z,anon,arms,site,preds,keys=load(tag)
    n=len(rows)
    s,t=classes(rows)
    mask=np.arange(n)<1536
    eligible=mask&(s==z[:n].argmax(1))
    change,keep=eligible&(s!=t),eligible&(s==t)
    group=Group(np.array([r['group'] for r in rows]),mask)
    policy=read(B/f'{tag}_summary.json')['material']['protect']
    effects=[]
    for k in ('R','joint'):
        win=arms[k].argmax(1)==t
        hit=(change&win)
        loss=(keep&~win)
        assert [int(hit.sum()),int(loss.sum())]==policy['counts'][k]
        effects.append((group.samples(hit)/group.samples(change),group.samples(loss)/group.samples(keep),win))
    a,b=effects
    match=np.minimum(a[0],b[0])
    r,j=[match*y/x for x,y,_ in effects]
    def discordant(ix):
        return [int((ix&a[2]&~b[2]).sum()),int((ix&b[2]&~a[2]).sum())]
    summary=dict(exploratory=True,rate=interval(match),R=interval(r),joint=interval(j),jointMinusR=interval(j-r),
                 changeOnlyWin_R_J=discordant(change),protectOnlyWin_R_J=discordant(keep))
    print(tag,summary)
    write(B/f'{tag}_protection.json',summary)
