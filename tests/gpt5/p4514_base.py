"""P4514. Existing Qwen3-14B color fields only. Preserve original exposure boundaries."""
from verify_p4513_reliability import *
import p4513_audit as audit13
import csv,sys,re
BASE14=BASE13.parent/'p4514'
REF14='54ab9375d5aa0baec33235e6394947d4cb4d691fa5bb3301a343a2f7061e7558'
SCOPE14='本次继续完全离线。本地去重和复算，不访问中心，不查重登记、上传或归档。'
FS=[*FRAMES,'botany']
NAMES14=BASE11/'names'/'local'
def prepare14():
    quota(BASE14);q=check13()
    need(file_sha(BASE13/'final.json')==REF14,'parent')
    item=read(BASE13/'final.json');aud=read(BASE13/'audit.json')
    need(item['audit']==file_sha(BASE13/'audit.json') and item['reliability']==file_sha(EX/'local'/'index.json')
        and item['script']==file_sha(HERE/'verify_p4513_final.py') and all(file_sha(HERE/k)==v for k,v in aud['code'].items()),'lineage')
    for key,root in [('attention',D13),('wording',FD13),('names',NR13/'local'),('test',WR13/'local')]:
        need(file_sha(root/'index.json')==aud['stages'][key] and src.inventory(root)==read(root/'index.json')['files'],'raw '+key)
    need(file_sha(NAMES14/'index.json')==read(BASE11/'audit.json')['stages']['names']['index'] and
        read(NAMES14/'index.json')['files']==src.inventory(NAMES14),'names')
    need(read(DT/'index.json')['files']==src.inventory(DT) and read(probe.D/'index.json')['files']==src.inventory(probe.D),'history')
    new=read(FD13/'questions.json')[64:]
    rows=testrows(q)
    need(len(rows)==1360 and len(new)==680,'grid')
    for i,x in enumerate(new):
        for v in (rows[i],rows[i+680]):
            need(all(x[k]==v[k] for k in ['code','name','field','family','noun','gold']) and
                 [x['ids'][j] for j in x['spans']['N']]==[v['ids'][j] for j in v['spans']['N']],'alignment')
    return q
def index14(root):
    d=root/'local';m=read(root/'offline_plan.json');ix=read(d/'index.json')
    need(ix['state']=='completed' and ix['files']==src.inventory(d) and ix['plan']==digest(m)==file_sha(root/'offline_plan.json')
          and file_sha(HERE/'p4514_base.py')==m['base'] and file_sha(HERE/m['file'])==m['code'],'stage '+root.name)
    return file_sha(d/'index.json')
def stage14(root,calc,spec):
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['plan','local','verify']);act=ap.parse_args().action
    q=prepare14();filename=Path(calc.__code__.co_filename)
    plan=dict(phase=4514,scope=SCOPE14,receipt=None,prior=REF14,grid=digest(q),snapshot=q['snapshot'],file=filename.name,
        code=file_sha(filename),base=file_sha(Path(__file__)),spec=spec,
        data={str(d.relative_to(BASE14.parent)):file_sha(d/'index.json') for d in [DT,probe.D,D13,FD13,NAMES14]},
        evidence='CPU only, post hoc on already inspected three frames. 85 same-genus same-reference-color dyads from 44 families. Fruit without ground truth. All layer counts start at zero. 4000 paired family draws seed4475 unless specified. No independent node or population claim.')
    d=root/'local';first=act=='local'
    if act!='verify':
        root.mkdir(exist_ok=True,parents=True);b.host.freeze(root/'offline_plan.json',plan)
    need(read(root/'offline_plan.json')==plan,'plan')
    if act=='plan':return
    if first:d.mkdir()
    start=parent.now();log=cpu_log(d) if first else lambda *args:None
    log('start',0,1)
    with threadpool_limits(limits=3):
        r,rows,summary=calc(q,log)
        b.host.write(d,r,rows,summary,first=first)
    if first:save(d/'index.json',dict(start=start,end=parent.now(),state='completed',plan=digest(plan),files=src.inventory(d)))
    print(parent.now(),root.name,act,len(rows),len(summary),index14(root),flush=True)
def field14(l):
    z=load_trace(l);m=np.load(FD13/f'hs{l}.npy',mmap_mode='r')
    def cat(k,i):
        x=np.concatenate([z[k],m[:,i]])
        return f64(x).reshape(3,85,2,2,2,5120).astype('f')
    return cat('last',0),cat('part',1),cat('end',2)
def grid14(q):
    table=testrows(q)[:680]
    with (NAMES14/'cases.csv').open(encoding='utf-8-sig') as stream:meta=list(csv.DictReader(stream))
    z=[t for i,t in enumerate(table) if i%8<4]
    need(len(meta)==170 and all(z[2*i]['code']==v['case']==z[2*i+1]['code'] for i,v in enumerate(meta)),'case ids')
    gold=np.array([r['gold'] for r in z]).reshape(85,2,2)
    need((gold==gold[:,:1,:1]).all(),'same color')
    clean=np.array([not v['conflictCodes'] for v in meta]).reshape(85,2).all(1)
    reference=np.array([len(v['flowerSources'].split())>=2 for v in meta]).reshape(85,2)
    words=[r['noun'] for r in z]
    token=[tuple(r['ids'][j] for j in r['spans']['N']) for r in z]
    balanced=np.ptp(np.array(list(map(len,token))).reshape(85,2,2),axis=1)
    noShare=np.array([not bool(set(token[i]+token[i+2])&set(token[i+1]+token[i+3])) for i in range(0,340,4)])
    return dict(terms=z,meta=meta,words=words,tok=token,y=gold[:,0,0],clean=clean,noShare=noShare,balanced=balanced.max(1)<=1,multi=reference)
def baseline14(q):
    z=[np.load(root/'scores.npz')['native'][:,0,0] for root in [D13,FD13]]
    scores=np.concatenate(z).reshape(3,85,2,2,2,16)[:,:,0]
    full=grid.b.color(scores.reshape(-1,16),q).reshape(3,85,2,2)
    y=grid14(q)['y']
    stable=(full==y[None,:,None,None]).all((0,3))
    need(stable.sum()==49 and stable.all(1).sum()==17,'full-vocab reliability')
    return scores,full,stable
def units14(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def spell14(g):
    def encode(a):
        lut={k:j for j,k in enumerate(sorted(set.union(*(set(x) for x in a))))}
        x=np.zeros((340,len(lut)),'f')
        for i,seq in enumerate(a):
            for k in seq:x[i,lut[k]]+=1
        return units14(x).reshape(85,2,2,-1)
    chars=['#'+s.lower()+'#' for s in g['words']]
    return dict(letters=encode([[s[j:j+3] for j in range(len(s)-2)] for s in chars]),tokens=encode(g['tok']),
          length=np.array([len(a) for a in g['tok']],float).reshape(85,2,2,1))
def draw14(f):
    _,idx=np.unique(f,return_inverse=True);n=int(idx.max()+1)
    ids=np.random.default_rng(4475).integers(n,size=(4000,n))
    a=np.zeros((4000,n));np.add.at(a,(np.arange(4000)[:,None],ids),1)
    return np.vstack([np.ones(len(f)),a[:,idx]])
