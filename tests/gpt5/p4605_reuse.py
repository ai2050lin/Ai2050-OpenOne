"""Scale and cross-example correlation on the finite selected panel."""
import numpy as np,json
from pathlib import Path
D=Path(__file__).resolve().parent/'result'
U=D/'p4605'
def metrics():
    sd=U/'share1/local';s=np.load(sd/'params.npz');a=np.load(D/'p4604/assoc2/local/assoc.npz')
    old=a['neutral'][:,4:,0].astype(float);X=s['X'][:,1].astype(float);V=s['V'].astype(float)
    sel=np.array(json.loads((U/'panel.json').read_text())['indices'])
    def align(y):
        p=y[:,0]-y[:,2];q=y[:,1]-y[:,3]
        cos=(p*q).sum(-1)/np.linalg.norm(p,axis=1)/np.linalg.norm(q,axis=1)
        return [float(cos.mean()),int((cos>0).sum())]
    z={'before':align(old)}
    for key in ['sum','matched','joint']:
        h=old+(X@s[key].T)@V
        z[key]=align(h)
    doc=json.loads((D/'p4602/panel.json').read_text())
    rows=np.load(sd/'ix.npz')['route'][328:]
    h=np.load(sd/'x8.npy',mmap_mode='r')[:,328:]
    name=np.stack([h[:,i,r['start']:r['end']].mean(1)for i,j in enumerate(rows)for r in [doc['rows'][j]]],axis=1).reshape(2,32,4,-1)
    z['third']=[align(r)for r in name]
    z['load']={}
    for k,obj in json.loads((sd/'load.json').read_text()).items():
        yy={a:np.array(v)[:,1] for a,v in obj['perPair'].items()}
        z['load'][k]=dict(wins=int((yy['matched']<yy['sum']).sum()),means={a:float(v.mean())for a,v in yy.items()},
            median={a:float(np.median(v))for a,v in yy.items()},example={a:float(v[4])for a,v in yy.items()})
    print(z)
    (U/'reuse.json').write_text(json.dumps(z,indent=1),encoding='utf8')
if __name__=='__main__':metrics()
