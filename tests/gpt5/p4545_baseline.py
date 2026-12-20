"""Reconcile a post-save width assertion. Never mutate the original stage or its status."""
from p4545_base import *
from p4545_route import SPEC,NAMES
def inspect_route():
    root=D/'route';d=root/'local';p=read(root/'offline_plan.json');v=read(d/'index.json')
    require(p['parent']==PREV and p['design']==SPEC and p['offline'] and p['receipt']is None and not check_provenance(v),'status')
    require(v['state']=='failed' and v['error'].rstrip().endswith('native F') and 'X[\'V\'][ix,0]' in v['error'],'only expected post-save assertion')
    require(all(sha(HERE/k)==h for k,h in p['code'].items())and v['plan']==sha(root/'offline_plan.json')and v['files']==files(d),'failed inventory')
    require(all(verify(k)==h for k,h in p['dependencies'].items()),'dependency')
    require(set(v['files'])=={'hs12.npy','h40.npy','path.npz','runtime.json','output.log'},'inventory')
    return sha(d/'index.json')
def run(d,store):
    X,ix,u,j,ids,start,end,tok,before,same=roster45()
    root=D/'route/local'
    z=np.load(root/'path.npz')
    ref=SRC/'chain/local';q=np.load(ref/'chain.npz')
    # fields() uses V for a B30 blocking contrast. Fetch raw scores explicitly after getdata checks.
    old=np.load(X['d']/'scores.npz')['scores'][ix,0]
    require(np.array_equal(old[:,:11],X['L'][ix,0]) and X['V'][ix,0].shape==(5808,),'shadowed V')
    require(old.shape==(5808,16) and z['native'].shape==(5808,24,15) and z['read'].shape==(5808,24,11),'dimensions')
    require(np.array_equal(z['native'][:,0],old[:,:15]),'natural 15 columns, max='+str(abs(z['native'][:,0]-old[:,:15]).max()))
    require(np.array_equal(z['ids'],ids) and np.array_equal(same,z['same']) and np.array_equal(ix,z['ix']),'axis')
    for key in ['native','V28','V30']:require(np.array_equal(z[key][same,:2],q[key][:-4,:2]),'matched '+key)
    require(z['trace'].shape==(8,5808,3,24,3) and all(np.isfinite(z[k]).all()for k in z.files),'trace')
    for key,n in [('hs12.npy',4),('h40.npy',2)]:
        h=np.load(root/key,mmap_mode='r')
        require(h.shape==(5808,n,5120) and np.array_equal(h[same,:2],np.load(ref/key,mmap_mode='r')[:-4,:2]),key)
    # Independently compare clean name-terminal states to P4531 all rows if available.
    h=np.load(root/'hs12.npy',mmap_mode='r')
    orig=oldstates(ids,12)
    require(np.array_equal(h[:,0],orig),'natural hs12')
    chk=np.load(D/'match/local/match.npz');other=chk['wrong']
    require(((tok==tok[other])|(np.arange(64)>=start[:,None])).all(),'unrelated prompt')
    require(np.array_equal(z['native'][~chk['ok'],17],z['native'][~chk['ok'],1]),'placeholder')
    v=dict(commonColumns=15,extraInPrior='logsumexp over entire vocabulary',matched=int(same.sum()),rows=len(ids),status='local revalidation; route still failed',raw=inspect_route())
    if store:save(d/'report.json',v)
    else:require(read(d/'report.json')==v,'report')
    print(v)
def protocol45(k,design,names,deps=()):
    p=protocol(k,design,[*names,'reconcile','route'],deps)
    p.update(failedSource=inspect_route())
    return p
if __name__=='__main__':
    calc(protocol45('baseline',dict(SCOPE45,firstFailure='c9e62607f990ee0ceaff99c60954bc27808cb274345ee09dcaa7615a3a3a260c',reason='fields() replaces V with the B30 contrast. Read the original indexed 16-column file directly, check 11 raw colors and all shared 15.',correction='Detected during run at 10:06 before any endpoint available. P4540 stores one extra full-vocabulary log-normalizer. Exact equality on all 15 shared columns, 11 colors, 2 leading token IDs and their scores. Additional independent natural hs12 on all 5808. No change of experiment or criteria.'),['baseline'],['match','rank']),run)
