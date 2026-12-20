"""Readback of the extra one-sided experiment chained after the first five."""
import p4482_verify as first
import p4482_single as s
from p4482_verify import (np,need,file_sha,read,save,lines,src,check_write,BASE,HERE,audit,same)
def main():
    check_write(BASE,2**20)
    first.main()
    v=read(BASE/'verification.json')
    need(file_sha(BASE/'verification.json')==s.REF,'first')
    t=audit.stage(s)
    need(v['stages']['shared']['end']<t['start'] and all(x['reasons']==['shared_domain'] for x in read(s.PF)['matches']),'ordering')
    _,q,h=s.design();report,tab,summary=s.score(q,h,False)
    need(report==read(s.D/'conclusion.json') and tab==lines(s.D),'replay')
    src.write_csv(s.D/'pairs.csv',summary)
    x=np.load(s.D/'scores.npy');w=np.load(s.D/'donors.npz')['weights'];f=s.fam(q)
    need(np.array_equal(w>0,f[:,None]!=f[None,:]),'families')
    same(w.sum(1),1.)
    ids=audit.decisions(x,q)
    need(ids.tolist()==[r['color'] for r in tab],'hues')
    y=x[:,:,:11].astype(float);y-=y.sum(2,keepdims=True)/11
    checks={}
    for tag,start in [('flower',0),('fruit',340)]:
        i=(np.arange(85)*4+start)[:,None]+[0,1]
        z=y[i]-y[i+2]
        err=lambda v:float(np.sum(v*v))
        loss=err(z[:,:,0]-z[:,:,3])
        C=1-loss/err(z[:,:,0]);I=1-loss/err(z[:,:,0]-z[:,:,2])
        a=report['color_'+tag]
        same(C,a['shared']['R'][0]);same(I,a['interaction']['R'][0])
        checks[tag]=dict(R=C,I=I)
    out=dict(stages=dict(v['stages'],single=t),bytes=v['bytes']+t['bytes'],previous=s.REF,
        reclassified=sum(v['audit']['reclassified'].values())+int(ids.size),single=checks,code=file_sha(HERE/'p4482_final.py'))
    path=BASE/'complete.json'
    if not path.exists():save(path,out)
    need(read(path)==out,'complete')
    print('verified',file_sha(path))
if __name__=='__main__':main()
