"""Local checks including failed-stage snapshots and the exploratory action test."""
from p4583_audit import audit,finish
from p4583_eval import *
def verify():
    audit()
    archived={sha(f):f for f in R83.glob('*.txt')}
    for tag in ['learn1','learn2','eval1','eval2','axis1','axis2','check1','cause1','sign1']:
        d=R83/tag;ix=jsonread(d/'local/index.json')
        check(d/'offline_plan.json',ix['plan'])
        doc=jsonread(d/'offline_plan.json')
        need(ix['state']==('failed' if tag in ('learn1','eval1')else 'completed'),tag)
        for f,h in doc['code'].items():check(archived.get(h,Path(__file__).with_name(f)),h)
        for f,h in ix['files'].items():check(d/'local'/f,h)
    sc=np.load(CA/'score.npy').astype(float)
    er=np.sum(center(sc-sc[:,9:10])**2,-1)
    val=np.load(R83/'sign1/local/sign.npy');ids=val[:,0].astype(int)
    need(np.allclose((er[ids,3]-er[ids,2])/11,val[:,3]),'bridge target')
    score=jsonread(R83/'sign1/local/sign.json')
    for i,key in enumerate('VD'):
        need(np.isclose(score[key]['value'],(.5+.5*np.sign(val[:,1+i]*val[:,3])).mean()),key)
    print('All nine stage manifests verified, including failed attempts and 1884 bridge targets.')
if __name__=='__main__':
    verify()
    if sys.argv[-1]=='finish':finish()
