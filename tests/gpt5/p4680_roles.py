"""Post hoc signed shift relative to the mean of the other nine colours."""
from p4680_metrics import *
for tag in models:
    rows=read(B/f'{tag}_test.json')['rows'][:1536]
    source,target=classes(rows)
    ix=np.arange(len(rows))
    mat=source!=target
    groups=Group(ix//64,mat)
    arms=np.load(B/tag[0]/'arms.npz')
    def pair(v):
        z=v[:1536].astype(float)
        origin=z[ix,source]
        goal=z[ix,target]
        avg=(z.sum(1)-origin-goal)/9
        return goal-avg,origin-avg
    report={}
    for key in ['ut','sc','joint','order','ts']:
        a,b=pair(arms[key]-arms['uc'])
        report[key]=dict(goal=groups.stat(a),source=groups.stat(b),goal_minus_source=groups.stat(a-b))
    a,b=pair(arms['ut']-arms['sc'])
    report['matched']=dict(goal=groups.stat(a),source=groups.stat(b),
        boundary=groups.stat(endpoint(arms['ut'][:1536],source,target)['margin']-
                             endpoint(arms['sc'][:1536],source,target)['margin']))
    r=arms['base'][:1536]
    u=arms['joint'][:1536]
    # Same order reversed in the entire pair. Test a different noun order on the same bead.
    report['flips']=dict(natural=groups.stat(r.argmax(1)==r[ix^2].argmax(1)),
                       joint=groups.stat(u.argmax(1)==u[ix^2].argmax(1)))
    print(tag,report)
    write(B/f'{tag}_roles.json',report)
