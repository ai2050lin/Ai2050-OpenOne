"""Verify offline provenance, repeated states, score arithmetic, controls and exports."""
from p4577_base import *
import csv
def verify():
    ensure()
    check(R/'final.json',PRE)
    check(ROOT75/'final.json',PARENT)
    idx=jsonread(D77/'index.json')
    need(idx['state']=='completed' and ix['offline'] and not ix['receipt'],'completed local')
    for k,h in idx['files'].items():check(D77/k,h)
    need(bank==make(),'materials')
    bad=HOME/'cross1'
    badref=jsonread(bad/'offline_plan.json')
    check(bad/'runner.py.txt',badref['code']['p4577_gpu.py'])
    need(badref['design']==ix['design'],'plan')
    check(D77/'h8_0.npy',jsonread(bad/'local/index.json')['files']['h8_0.npy'])
    # All score arms use same templates and native call; reference equality with P4576.
    short=np.load(D77/'score_1.npy')
    prior=np.load(R/'causal1/local/bf.npz')['score']
    need(np.array_equal(short[568:,1,0],prior[:,0]) and np.array_equal(short[568:,0,0],prior[:,9]),'F/E')
    need(np.array_equal(np.load(D77/'h8_1.npy',mmap_mode='r')[568:,0],np.load(R/'causal1/local/name7.npy',mmap_mode='r')),'h8')
    need(np.array_equal(np.load(D77/'query_1.npy')[568:],np.load(R/'causal1/local/up8.npy',mmap_mode='r')[1336:]),'query hs8')
    check(Path(__file__).with_name('p4577_input.py'),jsonread(A/'input.json')['code'])
    check(Path(__file__).with_name('p4577_ahead.py'),jsonread(A/'ahead.json')['code'])
    need(len(list(csv.DictReader((A/'by_item.csv').open(encoding='utf-8-sig'))))==4640,'CSV')
    pred=np.load(A/'ahead.npy')
    oldcell=np.load(R/'analysis/mse.npy')
    fixed=np.load(A/'input.npz')
    for j,key in enumerate(['own','weighted','interaction']):
        need(np.allclose(oldcell[:,[0,3,4][j]],fixed[key][568:,1],rtol=.0002,atol=1e-6),'old kernel')
    for f in [0,1]:
        p=jsonread(A/f'paths{f}.json')
        check(Path(__file__).with_name('p4577_paths.py'),p['code'])
        raw=np.load(D77/f'score_{f}.npy')
        v=raw.astype('f8').reshape(N,4,2,18,11)
        x=v-v.mean(-1,keepdims=True)
        need(np.isfinite(x).all(),'scores')
        for k,ids in splits.items():
            for d in [0,1]:
                r=x[ids,:,d,:,:]-x[ids,:,1-d,:1,:]
                err=(r*r).sum((0,1,3))
                gain=1-err/err[0]
                stored=p['groups'][k]['arms']
                need(np.allclose(gain,[stored[z][d]['g'][0]for z in ARMS],atol=1.e-10),'gain')
                need(np.allclose(gain,[2*stored[z][d]['proj'][0]-stored[z][d]['power'][0] for z in ARMS],atol=1.e-10),'sign')
        for l in [8,11,15,19,27,39]:
            state=np.load(D77/f'chain_{f}_{l}.npy')
            need(np.array_equal(state[:,0,0],state[:,1,0]),'reverse')
            if l<=19:
                need(np.array_equal(state[:,:,5],state[:,:,1]),'span-KV')
                need(np.array_equal(state[:,:,2],state[:,:,0]),'before late')
        for l in range(8,20):
            tab=np.load(D77/f'wo_{f}_{l}.npy')
            need(np.isfinite(tab).all() and tab[:,:,:2].min()>=0 and tab[:,:,:2].max()<=1.00001,'softmax')
            gram=tab[:,:,2:].reshape(-1,3,3)
            need(np.allclose(gram,gram.transpose(0,2,1),rtol=.001,atol=.00002),'gram')
        a=jsonread(A/'ahead.json')
        target=x[142:,:,0,5]-x[142:,:,0,0]
        for j in [0,1]:
            e=target.reshape(-1,1,11)-pred[j,f,:,:,1]
            g=1-(e*e).sum((0,2))/(target**2).sum()
            ref=[a['results'][str(j)+str(f)][name]['gain'][1][0] for name in a['models']]
            need(np.allclose(g,ref,atol=1e-6),'forecast')
    print('PASS: F/E, h8, queries, all 216 intervention estimates, ahead forecast, local sums and CSV')
def finish():
    fs=[p for p in HOME.rglob('*') if p.is_file() and p!=HOME/'final.json']+list(Path(__file__).parent.glob('p4577*.*'))
    manifest=dict(phase=4577,prior=PRE,scope='Local same machine only. No center. No client changes.',
     files={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(fs)})
    dst=HOME/'final.json'
    if dst.exists():need(jsonread(dst)==manifest,'manifest')
    else:save(dst,manifest)
    print(len(fs),sum(f.stat().st_size for f in fs),sha(dst))
if __name__=='__main__':
    verify()
    if sys.argv[-1]=='finish':finish()
