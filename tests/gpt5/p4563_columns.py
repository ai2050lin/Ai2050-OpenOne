"""Offline CPU-derived descriptive parameter usage, no model inference or weight export."""
from p4563_base import *
import struct,json
def run(d,store):
    src=Path(MODEL)
    h=read(D/'capture/offline_plan.json')['snapshot']['hashes']
    filename='model.safetensors.index.json'
    require(sha(src/filename)==h[filename],'weight map')
    names=read(src/filename)['weight_map']
    energy=np.empty((40,17408),np.float32)
    t=time.monotonic();seen=set();rows=[]
    for l in range(40):
        key='model.layers.'+str(l)+'.mlp.down_proj.weight'
        path=src/names[key]
        if path not in seen:
            require(sha(path)==h[path.name],'shard')
            seen.add(path)
        with path.open('rb')as f:
            n=struct.unpack('<Q',f.read(8))[0];head=json.loads(f.read(n))[key]
        require(head['shape']==[5120,17408]and head['dtype']=='BF16','tensor')
        W=np.memmap(path,dtype='<u2',mode='r',offset=8+n+head['data_offsets'][0],shape=(5120,17408))
        e=np.zeros(17408,dtype=float)
        for j in range(0,5120,256):
            y=(W[j:j+256].astype(np.uint32)<<16).view(np.float32)
            e+=np.square(y).sum(0,dtype=float)
        energy[l]=e
        require(np.isfinite(e).all()and(e>0).all(),'columns')
        z=np.load(D/'capture/local'/('z'+str(l)+'.npy'),mmap_mode='r')
        val=(z[1336:1340].view(np.uint16).astype(np.uint32)<<16).view(np.float32).astype(float)
        for name,coef in [('z',1.),('column',energy[l])]:
            p=val**2*coef;p/=p.sum(-1,keepdims=True)
            for i in [0,2]:
                for pos in range(2):
                    a,b=p[i,pos],p[i+1,pos]
                    x=np.minimum(a,b).sum()
                    require(abs(x-(1-.5*np.abs(a-b).sum()))<1e-12,'TV')
                    rows.append(dict(B=l,measure=name,order='PN'if i else'NP',place=['name','query'][pos],overlap=x))
        if l%4==0 or l==39:
            sec=time.monotonic()-t;msg=f'{now()} B{l} {l+1}/40 elapsed_s={sec:.1f} ETA_s={sec*(39-l)/(l+1):.1f}'
            print(msg,flush=True);check_write(d,10*2**20)
            if store:
                with(d/'output.log').open('a',encoding='utf8')as fp:print(msg,file=fp,flush=True)
    payload=energy.astype('<f4').tobytes()
    if store:(d/'norm2.bin').write_bytes(payload)
    else:require((d/'norm2.bin').read_bytes()==payload,'table')
    report(d,store,dict(watermelon=rows))
if __name__=='__main__':
    calc(protocol('columns',dict(SPEC,method='Deterministic per-column FP64 sum of squared BF16 down weights, FP32 export. Normalize z_j^2 * sum_i W_ij^2 across all j per sample and position. Common energy is sum of per-index minima, check with total variation. Compare to unweighted overlap on paired watermelon example. Exact grouping of elementwise energy, not energy of summed writes. No claim of prediction.'),['columns'],['audit','capture']),run)
