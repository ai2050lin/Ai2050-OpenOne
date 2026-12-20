from p4543_base import *
def run(d,store):
    data=np.load(D/sys.argv[1]/'local/fit.npz')
    require(np.array_equal(data['ids'],dev()[0]),'identities')
    a=data['score'];m=data['amplitude']
    pick=np.argsort(-a,kind='stable');amp=np.argsort(-m,kind='stable')
    rng=np.random.default_rng(SEED)
    rnd=rng.choice(pick[256:],256,replace=False)
    pack(d,'fixed.npz',dict(pick=pick,active=amp,random=rnd,alpha=data['alpha'],beta=data['beta'],down=data['down']),store)
    rows=[dict(rank=i+1,unit=j,signed=a[j],active=m[j],down=data['down'][j])for i,j in enumerate(pick)]
    check41(d,'rank.csv',rows,store)
    check41(d,'head.csv',[dict(head=i,alpha=data['alpha'][i],priorNorm=np.linalg.norm(data['beta'].reshape(40,128)[i])) for i in range(40)],store)
    print('unit top',pick[:6],'sum',a.sum(),'top256',a[pick[:256]].sum(),'2048',a[pick[:2048]].sum(),'drift',data['drift'].max())
if __name__=='__main__':
    calc(protocol('rank',SCOPE,['rank'],[sys.argv[1]]),run)
