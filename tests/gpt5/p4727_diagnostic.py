"""Post hoc checks: cross-genera replication, rotation law, direct link to margin alignment."""
from p4727_score import *
def diag(tag):
    d=R/tag
    x=np.load(old/tag/'stages.npy')[-1,0,1:9].astype(float).reshape(8,192,2,2,2,2,17)
    v=center((x[::2]-x[1::2])[...,words])*.5
    info={}
    for g,ix in [('same',slice(122)),('other',slice(122,None))]:
        for i in [0,1]:
            e=sq(v[:,ix,0,: ,i]).sum(2).transpose(1,2,0).reshape(-1,2,2,2)
            w=boot(len(e))
            y=delta(pool(np.vstack([np.ones(len(e)),w]),e))
            info[g+str(i)]=ci(np.c_[y,y[:,0]-y[:,1]])
    a=np.load(d/'stages.npy').astype(float)
    v=center(odd(a[-1,:41]))
    trace={}
    for g,ix in [('same',slice(122)),('other',slice(122,None))]:
        result={}
        y=v[ix,0]
        for i,j in [(0,8),(2,10)]:
            z=y[...,i:i+2,:]
            gram=np.einsum('nsqik,nsqjk->nqij',z,z)
            tot=gram.sum(0)
            H=tot/np.trace(tot,axis1=-2,axis2=-1)[:,None,None]
            Z=H[1]-H[0]
            spin=np.array([Z[1,1]-Z[0,0],-2*Z[0,1]])
            measured=delta(measures(y[...,j:j+2,:]).sum(0))[0]
            result['S'if i==0 else 'C']=dict(H=H,spin=spin,actual45=measured,norm=np.linalg.norm(spin),error=measured-spin[1])
        trace[g]=result
    doc=read(R/f'{tag}.json')
    ex=read(d/'case71.json')
    m=np.load(d/'base.npy')[:2000].reshape(250,2,2,2,17)
    ix=71*8
    direct=[]
    for i in range(8):
        row=doc['rows'][ix+i]
        v0=m[71].reshape(8,17)[i]
        direct.append(dict(text=row['text'],row=ix+i,ids=row['ids'],white=v0[9],yellow=v0[10],win=vocab[v0[:11].argmax()]))
    # Translation-invariant pair energy; compare full axis vs angular prediction.
    info['rotation']=trace;info['sample']=direct
    write(d/'diagnostic.json',summarize(info))
    print(tag,'P4726 both frames (other)',info['other0'][:,0],info['other1'][:,0])
    print(tag,'spin',[(k,y['spin'],y['actual45'],y['error'])for k,y in trace['other'].items()])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:diag(tag)
