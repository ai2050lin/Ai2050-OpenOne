"""All gains normalized by one common denominator per endpoint."""
from p4598_gpu import *
from p4597_score import ratio
def read98(tag):
    dr=valid98(tag)
    panel=jsonread(D/'panel.json');rr=panel['rows'];c=panel['main'];aliases=panel['aliases']
    need(not set(x['family'] for x in rr)&set(panel['oldFamilies']),'family')
    a,h=[np.array([x[k]for x in c])for k in 'ab']
    u,v,w=[np.array([x[k]for x in aliases])for k in 'atw']
    for r in rr:
        need(all(y[5:-7]==r['token'] for y in r['inputs']),'suffix')
    fam=np.array([r['family']for r in rr]);gold=np.array([r['gold']for r in rr])
    need((fam[a]==fam[h]).all()and(gold[a]!=gold[h]).all(),'main')
    need((fam[u]==fam[w]).all()and(gold[u]==gold[w]).all(),'alias')
    need(all(rr[i]['id']==rr[j]['id']!=rr[k]['id'] and rr[i]['form']!=rr[j]['form']==rr[k]['form'] and rr[k]['end']==rr[j]['end']for i,j,k in zip(u,v,w)),'alias identity')
    z=np.load(dr/'effects.npz');need(z['arms'].tolist()==arms98,'order')
    need(max(jsonread(dr/'checks.json').values())<.0005,'replay')
    return dr,rr,c,aliases,a,h,u,v,w,fam,gold,z
def contrast(g,better,other,base):
    return dict(gain=ratio(g,other-better,base),p=g.compare(better,other)['p'])
def reg(g,err,null):
    return ratio(g,null-err,null)
def metrics(g,errors,base,controls):
    res={k:contrast(g,errors['dynamic'],errors[k],base)for k in controls}
    holm(res)
    return res
comp=['local','fixed','roll','global','plain']
def parts(rr,a,h):
    lens=np.array([len(x['token'])for x in rr]);off=np.r_[0,lens.cumsum()]
    need(np.array_equal(lens[a],lens[h]),'length')
    L=lens[a];starts=np.r_[0,L.cumsum()]
    x,y=[np.concatenate([np.arange(off[v],off[v+1])for v in ids])for ids in [a,h]]
    return x,y,starts,L
def coeff98(rr,a,h,fam,Y,pred):
    g=Family(fam[a]);x,y,starts,L=parts(rr,a,h)
    def delta(u):return u[x].astype(float)-u[y].astype(float)
    d=delta(Y)
    def dot(p,q):
        s=(p*q).mean(1)
        return np.add.reduceat(s,starts[:-1])/L
    base=dot(d,d);errors={'zero':base}
    out={}
    for k,v in pred.items():
        p=delta(v);e=p-d;err=dot(e,e)
        errors[k]=err
        A,B,C=[g.avg(r)for r in (base,dot(p,p),dot(p,d))]
        out[k]=dict(gain=reg(g,err,base),cos=C/(A*B)**.5,norm=(B/A)**.5,oracle=C*C/(A*B))
        for lab,mask in [('first',starts[:-1]),('last',starts[1:]-1)]:
            out[k][lab]=reg(g,mse(e[mask]),mse(d[mask]))
        out[k]['mean']=g.avg(err)
    tests=metrics(g,errors,base,['zero']+comp)
    return dict(methods=out,tests=tests,zero=g.avg(base)),errors
def main98(X,fg,mask,detail=False):
    g=Family(fg[mask]);x=X[:,:,mask].transpose(2,1,0,3,4)
    source=x[:,0]
    losses={k:mse(x[:,i]-source)for i,k in enumerate(arms98)}
    base=losses['wrong'];out={}
    for i,k in enumerate(arms98):
        same=source.argmax(-1)==x[:,i].argmax(-1)
        z=dict(gain=reg(g,losses[k],base),damage=ratio(g,losses[k],base),top=g.ci(same.mean((1,2))),both=g.ci(same.all((1,2))),count=int(same.all((1,2)).sum()))
        if detail:
            z['frame']=[reg(g,mse(x[:,i,j]-source[:,j]),mse(x[:,1,j]-source[:,j])) for j in range(2)]
            z['direction']=[reg(g,mse(x[:,i,:,j]-source[:,:,j]),mse(x[:,1,:,j]-source[:,:,j])) for j in range(2)]
            z['benefit']=int((losses[k]<base).sum())
        out[k]=z
    rep=dict(n=int(len(source)),families=g.n,methods=out,baseline=g.avg(base))
    if detail:
        rep['tests']=metrics(g,losses,base,['wrong']+comp+['reverse'])
        ctrl={'actual':contrast(g,losses['actual'],base,base),'zero':contrast(g,losses['ampZero'],losses['zero'],base)}
        holm(ctrl);rep['controls']=ctrl
    return rep,losses
def alias98(Y,W,u,fam,aliases):
    target=Y[:,u].transpose(1,0,2)
    errors=[mse(target-z.transpose(1,0,2))for z in W.transpose(1,0,2,3)]
    hit=[(target.argmax(-1)==z.transpose(1,0,2).argmax(-1)).mean(1)for z in W.transpose(1,0,2,3)]
    eq,gen=[np.array([z[k]for z in aliases])for k in ['equal','genus']]
    out={};tests={}
    for key,mask in [('all',eq|~eq),('genus',gen),('equal',eq),('strict',eq&gen),('shift',~eq),('shiftGenus',~eq&gen)]:
        if not mask.any():continue
        g=Family(fam[u[mask]]);a,t1,t2=[err[mask]for err in errors]
        out[key]=dict(n=int(mask.sum()),families=g.n,base=g.avg(a),partial=reg(g,t1,a),full=reg(g,t2,a),top=[g.ci(x[mask])for x in hit])
        if key in ['all','genus']:tests[key]=contrast(g,t1,a,a)
    holm(tests);out['tests']=tests
    return out
def report98(tag):
    dr,rr,c,aliases,a,h,u,v,w,fam,gold,z=read98(tag)
    nat=center(z['nat40']);X=center(z['cross40']);alias=center(z['alias40'])
    need(np.max(abs(nat[:,np.stack([a,h],1)]-X[:,0]))<.0005,'self')
    masks=dict(main=np.ones(len(c),bool))
    correct=(nat.argmax(-1)==gold[None]).all(0)
    masks['facts']=correct[a]&correct[h]
    old=np.array([x['old']for x in rr])
    masks['unmarked']=~(old[a]|old[h])
    masks['shorter']=np.array([rr[i]['end']<=15 for i in a])
    m={};errors={}
    for k,sel in masks.items():
        if sel.any():
            note,e=main98(X,fam[a],sel,k=='main')
            if k=='main':errors=e
            m[k]=note
    U=np.load(D97/'grad1/local/basis.npz')['active'][:,:64]
    truth=np.load(dr/'h20.npy')@U
    pred=dict(np.load(D/'pred.npz'));coeff,cs=coeff98(rr,a,h,fam,truth,pred)
    als=alias98(nat,alias,u,fam,aliases)
    ex=[]
    for i,(j,k) in enumerate(zip(a,h)):
        x=X[:,:,i];col=[gold[j],gold[k]]
        ex.append(dict(id=i,names=[rr[s]['name']for s in (j,k)],family=fam[j],gold=[HUES[o]for o in col],fact=bool(masks['facts'][i]),
            tops=[[[HUES[t0]for t0 in row]for row in y]for y in x.argmax(-1)],
            gaps=(x[...,col[0]]-x[...,col[1]]).round(7).tolist(),raw={s:float(err[i]) for s,err in errors.items()}))
    m['alias']=als;m['coeff']=coeff
    m['calibration']=dict(perFrame=(nat.argmax(-1)==gold[None]).mean(1).tolist(),both=int(correct.sum()),names=len(rr),families=len(set(fam)),species=len({r['id']for r in rr}))
    m['fit']={k:dict(mean=v['mean'],std=v['std'])for k,v in jsonread(D/'fit.json').items()}
    np.savez(D/'loss.npz',**{'state_'+k:v for k,v in cs.items()},**errors)
    save(D/'result.json',m);save(D/'examples.json',ex)
    print(m['calibration'],flush=True)
    for k in arms98[1:]:
        y=m['main']['methods'][k];print(k,np.round(y['gain'],4),round(y['top'][0],4))
    print('coeff',coeff['methods']['dynamic'],'alias',als['genus'])
if __name__=='__main__':report98(sys.argv[-1])
