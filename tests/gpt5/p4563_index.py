"""Read-only local atlas. Hash all native slices; no model parameters or paths in the catalog."""
from p4563_base import *
import hashlib
def slices():
    yield 'route',40*2*40*3*4
    yield 'embedding',5120*4
    for j in range(41):yield 'hs'+str(j),5120*2*2
    for term in ('gate','z'):
        for j in range(40):yield term+str(j),17408*2*2
def build(d,store):
    b=read(D/'material/local/bank.json');c=field('capture');src=D/'capture/local'
    plan=read(D/'capture/offline_plan.json');snap=plan['snapshot']
    r=c['route'].transpose(1,0,2,3,4).copy()
    if store:np.save(d/'route.npy',r)
    else:require(np.array_equal(np.load(d/'route.npy'),r),'route')
    n=len(b['rows']);digest=[hashlib.sha256()for _ in range(n)]
    start=time.monotonic()
    for j,(name,size)in enumerate(slices()):
        p=(d if name=='route'else src)/(name+'.npy')
        data=np.load(p,mmap_mode='r')
        require(data.flags.c_contiguous and data.shape[0]==n and data.nbytes==size*n and data.offset==128,'binary '+name)
        for h,row in zip(digest,data):h.update(row)
        if j%10==0:
            sec=time.monotonic()-start
            print(now(),'digest',j+1,'/123 elapsed',round(sec,1),'ETA',round(sec*(122-j)/(j+1),1),flush=True)
            check_write(d,90*2**20)
    s=c['score'];top=classify(s[...,:11])
    for j,v in enumerate(b['rows']):
        v.update(hash=digest[j].hexdigest(),pred=top[j].tolist(),scores=s[j].tolist())
    doc=dict(schema='color_atlas.v1',phase=4563,run='p4563/capture/local',snapshot=snap['model_snapshot'],model=snap['model'],
        tokenizer=snap['tokenizer_sha256'],result=sha(src/'index.json'),material=sha(D/'material/local/index.json'),
        plan=sha(D/'capture/offline_plan.json'),measured=read(src/'index.json')['end'],
        status='local',attribute='color',**b)
    if store:save(d/'atlas.json',doc)
    else:require(read(d/'atlas.json')==doc,'atlas')
if __name__=='__main__':
    calc(protocol('view',dict(SPEC,budgetMiB=152,layout='color_atlas.v1: local offline supplement. SHA256 per case over little endian fixed layout described in slices(), native input sum and raw BF16 words. Separate records of interventions and reference labels. No automatic exposure.'),['index'],['material','capture']),build)
