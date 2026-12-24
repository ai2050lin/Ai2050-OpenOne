"""Same-host consistency checks and output hashes."""
from p4603_forecast import *
def verify(tag):
    parent63();doc=material62();dr=sealed63('grad1');pairs=doc['pairs']
    seal=jsonread(E/'seal.json')
    d=valid63(tag);pr=jsonread(d.parent/'offline_plan.json')
    check(E/'seal.json',pr['design']['sealed'])
    need(seal['time'].replace(' ','T')<jsonread(d/'index.json')['start'][:19],'timing')
    V=np.load(d/'output.npz');score=V['main'].astype(float);probe=V['probe'].astype(float)
    A,B=[np.load(dr/s,mmap_mode='c')for s in ['a.npy','d.npy']]
    K=np.load(dr/'grams.npz')['K'].astype(float)
    Q=np.load(E/'plan.npz');val=np.load(E/'values.npz')
    J0=J(val['F'][...,receivers]);obs=J(val['probe'])
    r=jsonread(E/'report.json');base=np.load(G/'base.npy').reshape(-1,16,11).astype(float)
    checks=[];errs=[];norms=[];rep=[];roll=[];strict=np.zeros((3,len(K),2),bool);taught=np.zeros_like(strict)
    for i,p in enumerate(pairs):
        if i in [0,40,81,82,100]:
            a=A[i].reshape(-1,17408).astype(float);b=B[i,use].reshape(-1,5120).astype(float)
            gram=((a@a.T)*(b@b.T)).reshape(8,33,8,33).sum((1,3))
            truth=K[i][np.ix_(use,use)]
            checks.append(float(np.linalg.norm(gram-truth)/np.linalg.norm(truth)))
        new=p['new'];mask=np.arange(11)!=new
        def contrast(s):return s[:,new]-np.log(np.exp(s[:,mask]).sum(1))
        def other(s):return s[:,7]-s[:,5]
        orig=base[i].argmax(-1)
        for side in (0,1):
            u0=6*side;v0=6-u0
            ix=[u0,u0+1,u0+3,u0+4,12+2*side,13+2*side];keep0=list(set(range(16))-set(ix))
            for j in range(3):
                c=Q['coef'][j,i,side]
                applied=[use[k]for k in np.flatnonzero(c)]
                allowed=[u0,u0+2,v0,v0+1,v0+2]+([u0+3]if j==1 else [v0+3]if j==2 else [])
                need(sorted(applied)==sorted(allowed),'label')
                norm=np.sqrt(c@K[i][np.ix_(use,use)]@c);norms.append(float(abs(norm/Q['norm'][i,side]-1)))
                s=score[i,j,side];top=s.argmax(-1);change=contrast(s)-contrast(base[i]);sign=1-2*side
                gap0=(change[4]+change[13]-change[10]-change[15])*.5*sign
                errs.append(float(abs(J0[j,i,side]-gap0)))
                strict[j,i,side]=(top[ix]==new).all()and(top[keep0]==orig[keep0]).all()
                taught[j,i,side]=top[u0]==new
            for j in range(4):
                value=other(probe[i,j,side])-other((score[i,j-1,side]if j else base[i])[receivers])
                rep.append(float(abs((value[0]-value[1]+value[2]-value[3])*.5*sign-obs[j,i,side])))
    for group in [85,98]:
        F=Families(pairs,group)
        for j,name in enumerate(methods):
            z=r[str(group)]['competition'][name]
            need(int(strict[j,F.on].all(1).sum())==z['strict']['both'] and int(taught[j,F.on].sum())==z['teach']['single'],'strict')
        for name,measure,maths in [('F',J0,methods),('probe',obs,['base']+methods)]:
            for j,k in enumerate(maths):
                roll.append(float(abs(F.avg(measure[j])-r[str(group)]['transfer'][name][k]['mean']['mean'])))
    need(max(checks)<.001 and max(norms)<1e-6 and max(errs+rep+roll)<1e-9,'audit')
    for h in np.load(E/'fold.npz').values():
        for i,p in enumerate(pairs):
            valid=[j for j,q in enumerate(pairs)if q['group']==98 or p['family']==q['family']]
            need(not h[2*i:2*i+2].reshape(2,len(pairs),2)[:,valid].any(),'fold')
    stats=dict(gram=max(checks),norm=max(norms),gap=max(errs),probe=max(rep),transfer=max(roll),primary=int(score.size//11),secondary=int(probe.size//11))
    save(E/'verified.json',stats);print(stats)
def finalize():
    parent63();sealed63('grad1');valid63('reload1');valid63('path1')
    paths=list(Path(__file__).parent.glob('p4603_*.py'))+[s for s in E.rglob('*')if s.is_file()and s!=E/'final.json']
    files={x.relative_to(ROOT).as_posix():sha(x)for x in sorted(paths)}
    save(E/'final.json',dict(phase=4603,scope='local, same run, no independent replication',parent=ref,files=files))
    for k,h in jsonread(E/'final.json')['files'].items():check(ROOT/k,h)
    print(len(files),sha(E/'final.json'))
if __name__=='__main__':
    if sys.argv[-1]=='final':finalize()
    else:verify(sys.argv[-1])
