"""Preserve first five-stage verification and add the outcome-linkage diagnostic."""
import p4485_link as link,p4485_verify as first
from p4485_verify import (BASE,cr,audit,np,save,read,file_sha,need,src,lines,check_write,HERE,threadpool_limits)
@threadpool_limits.wrap(limits=3)
def main():
    first.main()
    check_write(BASE,2**20)
    prev=BASE/'verification.json'
    need(file_sha(prev)=='a9fb6cf68393ee196d94b6ff907ae5d26bde4b1a0716584a21013d5deca981fc','first five')
    report=read(prev);st=audit.stage(link);link.prior()
    need(st['start']>report['stages']['risk']['end'],'time')
    _,q,s=link.design();r,t,a=link.score(q,s,False)
    need(r==read(link.D/'conclusion.json') and t==lines(link.D),'link')
    src.write_csv(link.D/'pairs.csv',a)
    terms=[];outputs=[]
    for l in (28,30):
        v=np.load(cr.D/f'block{l}.npz')['natural'].astype(float)
        v/=np.linalg.norm(v,axis=1)[:,None];terms.append(v)
        w=link.f64(np.load(link.paths.D/f'qkv{l}.npz')['o'][:,:128])
        outputs.append(v@w.T)
    for name,arr in [('output',outputs),('term',terms)]:
        u=np.column_stack(arr)
        for j,row in enumerate(t):
            start=4*j if j<47 else 376+4*(j-47)
            sims=[]
            for i in (start,start+(188 if j<47 else 340)):
                for a0 in (i,i+1):
                    b0=(a0^1)+1056;v=u[a0]-u[a0+2];w=u[b0]-u[b0+2]
                    sims.append((v@w)/max(1e-15,np.linalg.norm(v)*np.linalg.norm(w)))
            need(abs(row[name]-np.mean(sims))<1e-10,'link arithmetic')
    report['stages']['link']=st;report['bytes']+=st['bytes']
    report.update(first=file_sha(prev),final=file_sha(HERE/'p4485_final.py'),linkage_dyads=len(t))
    out=BASE/'complete.json'
    if not out.exists():save(out,report)
    need(read(out)==report,'final')
    print('checked',report['bytes'],file_sha(out))
if __name__=='__main__':main()
