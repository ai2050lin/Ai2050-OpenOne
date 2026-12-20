"""Replace a cross-padding bit comparison with within-padding negatives. Never interpret PN part as identity."""
import p4484_map as m
from p4484_map import *
from contextlib import contextmanager
ROOT=BASE/'align';D=ROOT/'local';PF=ROOT/'preflight.json'
FAIL='bb8a5595fa344c05ad19f93315d6bce87dd5dfd5e95e34f8f55bb386514a378c'
def design():
    return init(__file__,'align','同补齐位置核对因果前缀，在无部位物名处预测',
        '仅从尚未见部位的物名状态预测跨科后续响应，检验位置负控。',
        '原 map 在跨长度 PN 部位碰到差异，按相同填充与前缀要求逐位一致。排除 PN 部位读出，NP 物名原门不变。',
        RULE+' Correction to PN part negative after map stopped at hs2. Require all same-pad identical prefixes bit-exact; '
        'report cross-pad spread, discard this PN part view from all interpretations. NP name must remain exact across parts.',
        source(),dict(hashes=prev.IDX,failed=FAIL,criterion='three_mean',foldseed=4484),['p4484_map.py'])
def prior():
    need(file_sha(m.D/'index.json')==FAIL and read(m.D/'index.json')['state']=='failed','failed inventory')
    m.prior()
@contextmanager
def routes():
    output=m.D;old=m.record;checks=[]
    def record(q,l):
        v,_=layout();h=np.load(fresh.D/f'main_hs{l:02d}.npy',mmap_mode='r')
        need(np.array_equal(h[v[0,...,0],0],h[v[0,...,1],0]),'NP causal '+str(l))
        for j in [0,1]:
            ids=v[1,...,j].flatten();x=h[ids,1]
            position=np.array([64-len(q['cases'][i]['ids'])+q['cases'][i]['pos'][1] for i in ids])
            for p0 in np.unique(position):
                a=x[position==p0]
                need(np.array_equal(a,np.broadcast_to(a[0],a.shape)),'PN same pad causal '+str(l))
            u=f64(x);norm=np.linalg.norm(u[0])
            checks.append(dict(layer=l,part=j,positions=len(set(position)),versions=len({y.tobytes() for y in x}),
                max_distance=float(np.linalg.norm(u-u[0],axis=1).max()/max(norm,1e-12))))
        return h
    try:
        m.D=D;m.record=record;yield checks
    finally:m.D=output;m.record=old
def run(q,s):
    with routes() as checks:
        m.run(q,s);save(D/'parity.json',checks)
def score(q,s,first):
    with routes() as checks:
        a,t,r0=m.score(q,s,first)
    orig=read(D/'parity.json')
    need(len(orig)==82 and all(x in orig for x in checks),'controls')
    a['padding']=dict(max_versions=max(x['versions'] for x in orig),max_relative=max(x['max_distance'] for x in orig))
    return a,t,[z for z in r0 if (z['order'],z['pos'])!=('PN','part')]
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
