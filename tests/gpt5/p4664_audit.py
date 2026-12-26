from p4664_analyze import *
from itertools import permutations
def audit(tag):
    report=read(B/(tag+'_report.json'))
    d=B/(tag[0]+'1')
    z=np.load(d/'scores.npz')
    assert max(read(d/'checks.json').values())<.005
    y=z['pos'].astype(float)
    route=z['route'].astype(float)
    target=np.tile([a['gold']for a in objects],4)
    delta=y-y[63]
    g=delta-delta[:,np.arange(152),target,None]
    e=np.sqrt((g*g).sum(-1)/10)
    shap=np.zeros((6,152))
    for path in permutations(range(6)):
        mask=0
        for bit in path:
            new=mask|(1<<bit)
            shap[bit]+=e[mask]-e[new]
            mask=new
    shap/=720
    out={}
    for j,q in enumerate(['typical','usual']):
        sel=(np.arange(152)//38)%2==j
        def norm(x):return float(np.linalg.norm(x[:,sel]))
        def ratio(x):return float(x[sel].mean()/e[0,sel].mean())
        for i,k in enumerate(roles):
            assert abs(ratio(shap[i])-report[q]['slots'][k]['shapley'][0])<1e-6
        ifour=g[0]-g[31]-g[32]+g[63]
        signed=float((ifour[sel]*g[0,sel]).sum()/(g[0,sel]**2).sum())
        # Reconstruct all 64 output contrasts from single position differences.
        def model(order):
            est=np.repeat(g[:1],64,axis=0)
            for k in range(64):
                for i in range(6):
                    u=1<<i
                    if k&u:
                        est[k]+=g[u]-g[0]
                        if order==2:
                            for j in range(i):
                                v=1<<j
                                if k&v:est[k]+=g[u|v]-g[u]-g[v]+g[0]
            return norm((est-g[:64])[hold])/norm((g[:64]-g[:1])[hold])
        hold=[k for k in range(64) if k.bit_count()>=3]
        jx=design['targets'].index(12)
        examples={}
        for i in [jx,design['targets'].index(28)]:
            ids=sel&(np.arange(152)%38==i)
            examples[objects[i]['names'][1]]={str(k):float(1-e[k,ids].mean()/e[0,ids].mean()) for k in [1,2,4,8,16,31,32]}
        out[q]=dict(projected_interaction=signed,single_error=model(1),pair_error=model(2),examples=examples,
                    name_effect=float(np.linalg.norm(g[0,sel]-g[32,sel])/np.linalg.norm(g[0,sel])),
                    twenty_six_over_20=report[q]['read'][0]['gap26'][1])
        print(tag,q,'projected interaction, error 1/2',np.round([signed,model(1),model(2)],3),examples['番茄汁'])
    write(B/(tag+'_audit.json'),out)
if __name__=='__main__':
    check_write(B,1<<26)
    for tag in ['qwen','glm']:audit(tag)
