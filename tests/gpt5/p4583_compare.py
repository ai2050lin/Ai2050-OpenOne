"""Compare endpoint and pooled bases paired by plant and family; verify supplementary snapshots."""
from p4583_eval import *
from p4583_causal import grouped
def compare():
    for name in ['check1','axis1','axis2']:
        root=R83/name;ix=jsonread(root/'local/index.json')
        need(ix['state']=='completed','stage')
        check(root/'offline_plan.json',ix['plan'])
        doc=jsonread(root/'offline_plan.json')
        for f,h in doc['code'].items():check(Path(__file__).with_name(f),h)
        for f,h in ix['files'].items():check(root/'local'/f,h)
    q=jsonread(PA)['plants'];ff=np.array([z['family']for z in q if not z['train']])
    output={}
    for k,sub,family,sel in [('primary','',fam,keep),('newgenus','',fam,keep&novel),('transfer','transfer',ff,np.ones(len(ff),bool))]:
        r=grouped(family);dest=output[k]={}
        a,b0=[np.load(d/(sub+'metric.npz'))for d in (EV,R83/'axis2/local')]
        need(all(np.array_equal(a[t],b0[t])for t in ('owner','part','included','labels')),'order')
        for axis,z,w in [('H',a['h'],b0['h']),('V',a['v'][:,0],b0['v'][:,0]),('D',a['v'][:,1],b0['v'][:,1])]:
            def agg(x):
                arr=np.zeros((len(sel),x.shape[1]))
                np.add.at(arr,a['owner']//4,x);return arr
            old,new=agg(z),agg(w)
            need(np.allclose(old[:,[0,1,2,-1]],new[:,[0,1,2,-1]],rtol=1.e-5),'control')
            d=dest[axis]={}
            for i,key in enumerate(labels):
                d[key]=r(new[:,0]-new[:,i],new[:,0],sel)
                d[key]['change']=r(old[:,i]-new[:,i],new[:,0],sel)
            for key in ['direct','old','cross_joint']:
                d['self_vs_'+key]=r(new[:,labels.index(key)]-new[:,labels.index('self_joint')],new[:,0],sel)
        for key in ['self_joint','fixed_joint','cross_joint','add_joint','cross_teacher']:
            print(k,key,*[(round(dest[y][key]['value']*100,3),round(dest[y][key]['change']['value']*100,3))for y in 'HVD'])
    floor=jsonread(R83/'check1/local/bound.json')
    for d,axis in [(EV,'shared'),(R83/'axis2/local','256')]:
        a=np.load(d/'truth.npy')[-1,keep[id0]].sum(0)
        need(abs(1-(a[4]-a[5])/a[3]-floor['primary'][axis])<1.e-5,'bound')
    save(R83/'axis.json',output)
if __name__=='__main__':compare()
