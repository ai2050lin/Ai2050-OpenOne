"""Compare only pre-sealed route estimators on disjoint families and a third wording."""
from p4604_predict import *
def evalroutes(tag):
    doc,pnl=get64();indices,pairs,Z=groups64();ad=prev();gd=valid(tag)
    need(ad.parent.name=='assoc2','version')
    plan=jsonread(gd.parent/'offline_plan.json')
    check(O/'pred.json',plan['design']['forecast'])
    need(jsonread(O/'pred.json')['time'].replace(' ','T')<jsonread(gd/'index.json')['start'][:19],'seal')
    pred=np.load(O/'pred.npz');w=np.load(O/'weights.npz')
    dx=np.load(gd/'held.npz')
    # Check independent prefix manipulation, also in virgin colour frames.
    v=np.load(ad/'x8.npy')[82*4:].astype(float).reshape(32,16,4,3,5120)[:,:,:,0]
    namecos=np.stack([(unit(v[:,i]-v[:,i+6])*unit(v[:,i+3]-v[:,i+9])).sum(-1) for i in [0,1]]+
        [(unit(v[:,12]-v[:,14])*unit(v[:,13]-v[:,15])).sum(-1)],axis=1)
    res={};byhead={}
    for g in [85,98]:
        f=Families(pairs,g)
        obj=dict(neutral=[f.avg(w['cos'][indices,1,j])for j in range(4)],active=[f.avg(namecos[:,:,j])for j in range(4)])
        for key,heads in [('V',8),('M',40)]:
            # Stored order [pair, association, role, layer, output].
            v=dx[key].astype(float).transpose(0,2,1,3,4)
            y=v[:,:,1:]-v[:,:,:1]
            e={};obj[key]={}
            for method in ['zero','role','emb','hs8']:
                hat=y*0 if method=='zero' else pred[key+method]
                e[method]=np.square(y-hat)
                need(y.shape==hat.shape,'shape')
                obj[key][method]=dict(mse=f.avg(e[method]),perCondition=[f.avg(e[method][:,:,j])for j in range(3)],
                    latin=f.avg(e[method][:,::2]),alias=f.avg(e[method][:,1::2]))
                byhead[str(g)+key+method]=e[method][f.on].reshape(f.on.sum(),4,3,6,heads,-1).mean((0,1,5))
            obj[key]['primary']=holm({m:f.test(e[m]-e['hs8'])for m in ['zero','role','emb']})
            obj[key]['rmsByLayer']=np.sqrt(e['zero'][f.on].mean((0,1,2,4))).tolist()
            obj[key]['improveByLayer']=(1-e['hs8'][f.on].mean((0,1,2,4))/e['zero'][f.on].mean((0,1,2,4))).tolist()
        res[str(g)]=obj
    save(O/'routes.json',res)
    np.savez(O/'head-errors.npz',**byhead)
    for g,o in res.items():
        print(g,o['neutral'],o['active'])
        for k in ['V','M']:
            z=o[k]
            print(k,[round(1-z['hs8']['mse']/z[x]['mse'],4)for x in ['zero','role','emb']],[(x,round(t0['adjusted'],5))for x,t0 in z['primary'].items()])
if __name__=='__main__':evalroutes(sys.argv[-1])
