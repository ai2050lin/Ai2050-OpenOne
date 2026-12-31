"""Read-only BF16 snapshot, structural output weights. No model forward."""
from p4772_panel import *
import struct
G8=read(R/'main/lock.json')['units']
folder=MODELS['llama']
def mapped(name):
    path=folder/read(folder/'model.safetensors.index.json')['weight_map'][name]
    assert str(path.relative_to(ROOT))in read(R/'verified.json')
    with path.open('rb')as f:
        n=struct.unpack('<Q',f.read(8))[0]
        h=json.loads(f.read(n))[name]
    assert h['dtype']=='BF16'and np.prod(h['shape'])*2==h['data_offsets'][1]-h['data_offsets'][0]
    return np.memmap(path,mode='r',offset=n+8+h['data_offsets'][0],shape=tuple(h['shape']),dtype='<u2')
def fp(x):return (x.astype('<u4')<<16).view('<f4')
def main():
    release.mkdir(parents=True,exist_ok=True)
    norm=fp(mapped('model.norm.weight'));down=fp(mapped('model.layers.31.mlp.down_proj.weight')[:,G8])
    w=mapped('lm_head.weight')
    D=np.concatenate([(fp(w[j:j+2048])*norm)@down for j in range(0,len(w),2048)])
    targets=sum(read(R/'llama.json')['cols'],[]);test=np.load(R/'main/part640.npz')['direct']
    error=float(np.max(abs(D[targets]-test)))
    assert error<1.e-5,error
    tk=Tokenizer.from_file(str(folder/'tokenizer.json'))
    def token(i,v):return [int(i),tk.decode([int(i)],skip_special_tokens=False),float(v[i])]
    rank={}
    for uid,v in zip(G8,D.T):
        order=np.argsort(-v)
        rank[str(uid)]=dict(high=[token(i,v)for i in order[:12]],low=[token(i,v)for i in order[:-13:-1]],rank1=(np.argsort(order)[targets]+1).tolist())
    write(release/'vocabulary.json',dict(error=error,count=len(D),ids=targets,units=rank,scope='per positive unit z before final RMS divisor, not activation or behavioral selectivity'))
    np.save(release/'directions.npy',D)
    print(error,D.shape)
    for k,v in rank.items():print(k,v['rank1'],[q[1]for q in v['high'][:3]],[q[1]for q in v['low'][:3]])
if __name__=='__main__':main()
