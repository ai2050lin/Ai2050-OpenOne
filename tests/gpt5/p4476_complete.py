"""Final P4476 inventory and independent single-name retrieval from raw states."""
import p4473_verify as audit,p4476_identity as task
from p4476_identity import (BASE,nat,fc,np,read,save,need,threadpool_limits,file_sha)
from p4476_inventory import check_write,HERE,src
@threadpool_limits.wrap(limits=3)
def main():
    check_write(BASE,2**20)
    check=BASE/'verification.json';need(file_sha(check)==task.REF,'previous')
    old=read(check);stage=audit.stage(task)
    for name,v in old['stages'].items():
        loc=BASE/name/'local'
        need(file_sha(loc/'index.json')==v['index'] and src.inventory(loc)==read(loc/'index.json')['files'],'index refresh')
    rows=fc.data()['cases'];ids=[i for i,r in enumerate(rows) if r['field']=='flower' and r['panel']!='organ']
    x=audit.bits(np.load(nat.D/'main_hs32.npy',mmap_mode='r')[ids,3]).astype(float)
    x=x.reshape(-1,2,2,2,5120)
    raw=np.load(task.D/'cos.npz')['hs32'];N=len(x);ranks=np.empty((N,4,2),int)
    assignments=np.empty((N,2),bool)
    def unit(v):
        w=v.reshape(-1,5120);w=w-w.mean(0)
        return w/np.linalg.norm(w,axis=1,keepdims=True)
    for j in [0,1]:
        a=unit(x[:,0,j]);b=unit(x[:,1,1-j])
        c=a@b.T;need(abs(c-raw[j]).max()<1e-10,'cosine')
        for i in range(N):
            sl=slice(i*2,i*2+2)
            assignments[i,j]=np.dot(a[2*i]-a[2*i+1],b[2*i]-b[2*i+1])>0
            for d,y in enumerate([c,c.T]):
                ranks[i,j+2*d]=np.sum(y[sl]>=y.diagonal()[sl,None],1)
    v=read(task.D/'conclusion.json')['all']['hs32']
    need(v['top1_n']==(ranks==1).sum() and v['top5_n']==(ranks<=5).sum() and v['joint_n']==assignments.sum()
        and v['all8_n']==(ranks==1).all((1,2)).sum(),'evaluation')
    out=BASE/'completion.json'
    report=dict(previous=task.REF,identity=stage,local_only=True,code=file_sha(HERE/'p4476_complete.py'),retrieval=ranks.size,
            size=old['size']+stage['bytes']+sum(x.stat().st_size for x in (BASE/'source').glob('*')))
    if not out.exists():save(out,report)
    need(read(out)==report,'completion')
    print('verified',report['size'],file_sha(out))
if __name__=='__main__':main()
