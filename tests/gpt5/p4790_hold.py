"""Node-specific reuse test on an older panel, excluding every name used to select the node."""
from p4790_panel import *
V=R/'hold'
def design(rows):
    return [make(r['id'],f,a)for r in rows if r['name']not in ('dandelion','nasturtium') for f in (0,1)for a in ['raw','off','remove','alone','active']]
def patch(b,z,base,g,data,traces,y):
    from p4790_run import gpu,cpu,t
    w=b.mlp.down_proj.weight
    assert int(g[0][1])==1925 and int(g[1][1])==7888
    val=z[:,g[0]]@w[:,g[0]].T
    target=z[:,1925,None]*w[:,1925];ctrl=z[:,7888,None]*w[:,7888]
    equal=t.nn.functional.normalize(ctrl,dim=1)*target.norm(dim=1,keepdim=True)
    act=np.array([x['arm']for x in data])
    dx=t.zeros_like(val[base])
    for k,h in {'off':-val,'remove':-target,'alone':target-val,'active':-equal}.items():
        sel=gpu(act==k);dx[sel]=h[base[sel]]
    err=float((equal.norm(dim=1)-target.norm(dim=1)).abs().max())
    assert err<.0001
    traces.update(delta=cpu(dx.norm(dim=1)),error=np.array(err))
    return dx
if __name__=='__main__':
    if 'prepare'in sys.argv:
        check_write(V,10<<30);V.mkdir(exist_ok=True);assert not(V/'seal.json').exists()
        d=read(prev/'glm.json');rows=read(prev/'panel.json');oldnames=set(r['name']for r in read(R/'panel.json'))
        assert {x['name']for x in rows}&oldnames=={'dandelion','nasturtium'}
        assert d['shared']==read(R/'glm.json')['shared'] and d['ctrl'][1]==7888
        write(V/'glm.json',d);write(V/'panel.json',rows)
        print(len(design(rows)))
        write(V/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in [V/'glm.json',V/'panel.json',V/'plan.md',R/'seal.json',R/'edges/conclusion.json',prev/'final.json',src/'p4790_hold.py',src/'p4790_run.py',src/'p4790_panel.py',src/'p4790_cross.py']})
    else:
        import p4790_run as engine
        engine.R=V;engine.design=design;engine.patch=patch;engine.go('glm')
