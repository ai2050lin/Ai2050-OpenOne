"""Exploratory conditioning on joint successes. Not a randomized equal-success test."""
from p4623_score import *
def main():
    check_write(V,1<<22)
    f=np.load(V/'behavior.npz')
    a=np.load(V/'core1/out.npz')
    report={}
    for k in ('true','refresh'):
        plain,guard=['%s_%s_'%(m,k)for m in methods]
        sel=f[plain+'goal'] & f[guard+'goal']
        ids=f[plain+'eligible']
        x,y=[f[m+'harm'].sum(-1)for m in (plain,guard)]
        assert np.array_equal(ids,f[guard+'eligible']) and ids.sum()==35
        out=dict(overlap=count(sel),overlapEligible=count(sel&ids[:,None]),damageBoth=[count0[sel].sum().item() for count0 in (x,y)],
            eligibleDamage=[v[ids].sum().item() for v in (x,y)],eligibleGoals=[count(f[m+'goal'][ids]) for m in (plain,guard)],
            deltaPerProtected=ci23((y-x)/16),eligibleBoth=[count(f[m+'full'][ids].all(1))for m in (plain,guard)])
        print(k,out);report[k]=out
    # Joint correctness of held name matching and both baseline questions.
    good=(a['names'][:,1,4:,0]>a['names'][:,1,4:,1]).all(1)
    obs=np.load(V/'actual.npz')['q14'][:,1,3]
    ok=good & ids
    report['qualified']=dict(n=count(ok),nameSelect=count(ok&(obs[:,0]>abs(obs[:,1]))),goals=count(f['guard_refresh_goal'][ok]),full=count(f['guard_refresh_full'][ok]))
    print(report['qualified'])
    d=checked23('reuse1')
    for file,h in read(d/'plan.json')['code23'].items(): assert sha(V.parent.parent/file)==h
    write(V/'paired.json',report)
if __name__=='__main__':main()
