from p4618_score import *
import csv
def main():
    check_write(L,1<<25);docs={}
    for tag in ['capture1','route1','edit1']:
        d=verified18(tag)
        plan=read(d/'plan.json')
        for name,h in plan['code'].items():assert sha(Path(__file__).with_name(name))==h
        for name,h in plan['docs'].items():assert sha(L/name)==h
        docs[tag]=read(d/'check.json')
    for f in ['seal','lock']:
        obj=read(L/(f+'.json'))
        for name,h in obj.get('files',obj).items():assert sha(ROOT/name)==h
    z=np.load(L/'tm.npy')
    for i in [0,1]:
        q=kernel[:,2*i:2*i+2,2-2*i:4-2*i]
        assert np.allclose(z[:,i,0],(q[:,0,0]+q[:,1,1]-q[:,0,1]-q[:,1,0])/4)
        assert np.allclose(z[:,i,1],(q[:,0,0]-q[:,0,1]+q[:,1,0]-q[:,1,1])/4)
    f=np.load(L/'adapter.npz');u=f['coeff'];k=np.load(J/'capture2/kernel.npy')[test,:4,:4]
    check=np.einsum('mnik,nkl,mnil->mni',u,k,u)
    assert np.allclose(check,f['norms']**2)
    v=np.load(L/'i6.npz')
    with open(L/'forecast.csv','w',newline='',encoding='utf-8-sig')as fp:
        w=csv.writer(fp);w.writerow(['pair','family','hold','A','B','source','T','M','eligible']+[c+'_'+j for c in pred['methods']for j in ['T','M']]+['I6_loss_'+c for c in ['zero',*pred['methods'],'twoSingles']])
        for i,p in enumerate(orig['pairs']):
            for j in range(2):
                T,M=z[i,j]
                w.writerow([i,p['family'],i in test,*[a['names'][j]for a in p['ab']],j,T,M,T>abs(M),*pred['tm'][:,i,j].flatten(),*v['loss'][:,i]])
    docs['n']=len(read(L/'rows.json'))
    docs['normResidual']=float(abs(check-f['norms']**2).max())
    # independent strict rule from the unsummarized 11-color tensors
    y=np.load(L/'edit1/scores.npy');w=y[0].argmax(-1);ids={}
    for j,m in enumerate(f['methods']):
        fwd=y[1+2*j:3+2*j].argmax(-1)
        target=np.tile(w,(2,1,1))
        for i in range(2):target[i,:,i:8:2]=new[test,None]
        success=(fwd==target).all((0,2))
        ids[m]=test[success].tolist()
        assert ids[m]==read(L/'protection.json')[m]['hold']['ids']
    docs['strictTop']=ids;write(L/'audit.json',docs)
    print(docs['n'],docs['normResidual'],ids)
if __name__=='__main__':main()
