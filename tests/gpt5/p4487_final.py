"""Confirm all five local stage inventories. Recompute product recovery from first token scores."""
import p4487_verify as prior,p4487_transfer as transfer
from p4487_verify import (BASE,need,save,read,audit,file_sha,np,threadpool_limits,field,forecast,native,coverage,
                     lines,DEV,HOLD,both,getgrid,HERE,near)
@threadpool_limits.wrap(limits=3)
def main():
    transfer.prior()
    out=prior.verify([field,forecast,native,coverage])
    need(out==read(BASE/'audit.json'),'first four')
    info=prior.replay(transfer);q=getgrid()
    need(out['stages']['native']['end']<info['start'],'serial')
    x=np.load(transfer.D/'scores.npy')
    decisions=audit.decisions(x,q)
    for i,r in enumerate(lines(transfer.D)):
        need(r['case']==q['cases'][DEV+i]['case_id'] and
          list(decisions[i])==[r[k] for k in transfer.ARMS],'tokens')
    rep=read(transfer.D/'conclusion.json')
    for i,k in enumerate(['card','profile']):
        v=x[i*HOLD:(i+1)*HOLD,:,:11].astype(float).reshape(85,4,2,transfer.L,11)
        z=np.einsum('j,ijnkl->inkl',[1,-1,-1,1],v)
        z-=z.mean(-1,keepdims=True)
        den=((z[:,:,0]-z[:,:,2])**2).sum()
        for j,arm in enumerate(transfer.ARMS):
            near(1-((z[:,:,0]-z[:,:,j])**2).sum()/den,rep[k][arm]['tests']['cut']['R'][0])
    out.update(earlier=transfer.PAR,additional_script=file_sha(HERE/'p4487_final.py'),
               bytes=out['bytes']+info['bytes'],extra_arms=transfer.L,total_decisions=out['decisions']+decisions.size)
    out['stages']['transfer']=info
    path=BASE/'complete.json'
    if not path.exists():save(path,out)
    need(read(path)==out,'readback')
    print(out['bytes'],out['total_decisions'],file_sha(path))
if __name__=='__main__':main()
