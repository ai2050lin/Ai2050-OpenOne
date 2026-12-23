"""Fixed linear diagnostics in 68 module kernels. No access to intervention effects during projection."""
from p4588_material import *
def screen():
    check88()
    root=P/'p4585'
    check(root/'final.json','15eb8bc7ca8657f66b1dd063b1e57540f443615d77aa0addede69c7b4861d94a')
    for f in ['grad2/local/kernel.npz','panel.json','combined/scores.npz','step3/local/scores.npz']:
        check(root/f,jsonread(root/'final.json')['files']['tests/gpt5/result/p4585/'+f])
    kr=np.load(root/'grad2/local/kernel.npz');meta=jsonread(root/'panel.json')
    def align(x):return np.stack([x,x[:,np.r_[6:12,0:6]][:,:,np.r_[6:12,0:6]]],1)
    def stats(y):
        transfer=(y[:,:,1]>=.5)&(y[:,:,3]>=.25)
        safe=(abs(y[:,:,[6,9,2]])<=.1).all(-1)
        extra=(abs(y[:,:,[7,10,5,8,11]])<=.1).all(-1)&(y[:,:,4]>=.25)
        return [int(x.all(1).sum())for x in (transfer,safe,transfer&safe,transfer&safe&extra)]+[int((transfer&safe).sum())]
    names='self rewrite leaf alias aliasRewrite aliasLeaf near nearRewrite nearLeaf wrong wrongRewrite wrongLeaf'.split()
    rows=[];data={};summary={}
    for key in kr.files:
        if key=='restricted':continue
        a=align(kr[key].astype('f8'))
        need(np.max(abs(a-a.swapaxes(-1,-2)))/np.max(abs(a))<1e-5,'asymmetry')
        a=(a+a.swapaxes(-1,-2))/2
        for method,inds in [('plain',[0]),('neighbor',[0,6]),('two',[0,6,2]),('taught',[0,6,2,3,9])]:
            mat=a[:,:,inds][:,:,:,inds]
            target=np.broadcast_to([float(i in [0,3])for i in inds],mat.shape[:-1])
            need(np.min(np.linalg.eigvalsh(mat))>0,'not SPD')
            z=np.linalg.solve(mat,target[...,None])[...,0]
            y=(z[...,None,:]@a[:,:,inds])[:,:,0]
            need(np.allclose(y[:,:,inds],target,atol=1.e-6),'fit')
            cost=np.sqrt((z*target).sum(-1)*a[:,:,0,0])
            data[method+'_'+key]=y
            rows.append([key,method,*stats(y),float(np.median(cost)),*y.mean((0,1)).tolist(),*abs(y).mean((0,1)).tolist()])
    header=['module','method','transfer','safe','both','extra','directions','cost']+names+['abs_'+k for k in names]
    with (D/'modules.csv').open('w',encoding='utf8',newline='')as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
    np.savez(D/'modules.npz',**data)
    for method in ['plain','neighbor','two','taught']:
        a=[x for x in rows if x[1]==method]
        mx=[max(z[j]for z in a)for j in range(2,7)]
        summary[method]=dict(maximum=mx,modules=len(a),covered=[sum(z[j]>0 for z in a)for j in range(2,7)],best=[z[0]for z in a if z[4]==mx[2]][:5] if mx[2]else [])
    for key in ['B0O','B13D','B19D','guard','restricted']:
        v=np.load(root/('step3/local/scores.npz'if key=='guard'else 'combined/scores.npz'))
        margin=lambda y:y[...,1]-y[...,9]
        q=margin(v[key][:,:,0])-margin(v['base'])[:,None]
        y=np.stack([q[:,0],np.roll(q[:,1],-6,axis=1)],1)
        need((abs(y[:,:,0])>.01).all(),'self')
        summary[key]=stats(y/y[:,:,:1])
    save(D/'screen.json',summary)
    print(summary)
if __name__=='__main__':screen()
