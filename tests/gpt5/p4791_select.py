"""Discovery only. No confirmatory prompt or output enters the selection."""
from p4791_verify import *
D=R/'discovery'
def select():
    p=D/'glm'
    for f,h in read(p/'done.json').items():assert sha(p/f)==h
    tr=np.load(p/'native.npz');prev=np.load(old/'glm/trace.npz')
    gu=prev['rawGU'][:,[1,10]].astype(float);rms=prev['rms'].astype(float)
    y=np.repeat([x['group']=='ornamental'for x in read(old/'panel.json')],2)
    lock={}
    for j in range(29,36):
        z=tr[f'z{j}'].astype(float);w=tr[f'proj{j}'];n=tr[f'norm{j}']
        size=np.sqrt((z*z).mean(0))*n;coef=z/rms
        G=(coef[y].mean(0)-coef[~y].mean(0))*w[0]
        U=((gu[y,1]-gu[y,1].mean())@coef[y])*w[1]/np.sum((gu[y,1]-gu[y,1].mean())**2)
        g=np.argsort(-G)[:2].tolist()
        u=[int(k)for k in np.argsort(-U) if k not in g][:2]
        used=set(g+u);c=[]
        for k in g+u:
            v=next(int(t)for t in np.argsort(abs(size-size[k])) if t not in used)
            c.append(v);used.add(v)
        lock[str(j)]=dict(G=g,U=u,C=c,gateScore=G[g+u+c].tolist(),upScore=U[g+u+c].tolist(),strength=size[g+u+c].tolist())
        print(j,g,u,c)
    return lock
if __name__=='__main__':
    if 'seal'in sys.argv:
        D.mkdir(exist_ok=True);assert not (D/'seal.json').exists()
        write(D/'glm.json',read(old/'glm.json'))
        write(D/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in [D/'glm.json',R/'verified.json',R/'discovery.md',src/'p4791_verify.py',src/'p4791_discover.py',src/'p4791_select.py']})
    else:
        assert not(R/'groups.json').exists();write(R/'groups.json',select())
