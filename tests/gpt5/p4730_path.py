"""Supplementary path-level decomposition, tagged by matching and word subset."""
from p4730_score import *
def main(tag):
    doc=read(R/f'{tag}.json');d=R/tag
    eq=coord(doc)
    g=genus[eq//4]
    base=np.load(d/'base.npy')
    old=read(prev29/f'{tag}.json')['rows']
    oldlogits=np.load(prev29/tag/'base.npy')
    ref={u['text']:i for i,u in enumerate(old)}
    a,b=zip(*[(i,ref[u['text']])for i,u in enumerate(doc['rows'][:len(base)]) if u['text']in ref])
    assert all(doc['rows'][i]['ids']==old[j]['ids']for i,j in zip(a,b))
    err=(base[list(a)].astype(float)-oldlogits[list(b)])
    out=dict(n=len(a),maxerr=float(abs(err).max()),rms=float(np.sqrt((err*err).mean())))
    def analyze(own,nm):
        raw=own[:,:3][:,:,eq]
        def c(s0,n,t):return (raw if n==t else nm)[t^s0,:,:,t]
        y=(c(0,0,0)-c(1,1,1))*.5
        paths=[]
        for k in (1,2,4,7):
            paths.append(sum((1 if not (k&j).bit_count()%2 else -1)*c(j&1,(j>>1)&1,j>>2) for j in range(8))/8)
        x,e,r=y
        results={}
        for typ,mask,fn in [('joint',eq>=0,lambda x:x),('color',eq>=0,lambda x:center(x[...,:11])),
                         ('sci',(eq%4)<2,lambda x:x),('alias',(eq%4)>=2,lambda x:x),
                         ('same',~diff[eq//4],lambda x:x),('diff',diff[eq//4],lambda x:x),
                         ('reported',eq%2==0,lambda x:x),('usual',eq%2==1,lambda x:x)]+[('axis'+str(j),eq>=0,lambda x,j=j:x[:,j])for j in range(4)]:
            z=fn(x[mask]);den=ss(z)
            ratios={'E':sub(z,fn(e[mask])),'R':(dot(z,fn(r[mask])),den)}
            for nm,p in zip(['S','N','T','SNT'],paths):
                for j,typ0 in enumerate('XER'):
                    ratios[nm+typ0]=(dot(fn(p[j,mask]),z),den)
            results[typ]=stats(g[mask],ratios)
        return results
    raw=data(d,'own')
    gap=(raw[0,0,:,0]-raw[0,0,:,1])*.5
    out['rms_delta']=float(np.sqrt((gap*gap).mean()))
    out['layers']=[]
    for stage in range(3):
        v=analyze(data(d,'own',stage),data(d,'name',stage))
        out['layers'].append(v['joint'])
    out['final']=v
    print(tag,out['n'],out['maxerr'],out['rms_delta'],{k:round(a[0],4)for k,a in v['joint'].items()})
    write(d/'paths.json',out)
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:]or MODELS:main(tag)
