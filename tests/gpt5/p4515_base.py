"""Offline P4515. Bind parent, snapshots and raw sources before scoring."""
from p4514_right import *
import p4476_inventory as inv
from collections import Counter,defaultdict
R15=BASE14.parent/'p4515'
A15=R15/'references';G15=R15/'screen';DG=G15/'local'
PARENT15='9b01bef95ab45811ceb486cd07ca008465b79dfa40b8c6d2fa6b0f03e72d2edc'
MODE15='本次按用户连续离线指令，不访问中心，不查重、登记、上传或归档。'
HIST15=['p4476/natural','p4477/natural','p4478/fresh','p4478/sentence']
def olddir(s):return BASE14.parent/s/'local'
def files15(root,names):
    ix=read(root/'index.json')
    need(all(file_sha(root/x)==ix['files'][x] for x in names),str(root))
def prepare15():
    check_write(R15,512*2**20)
    ix=read(BASE14/'audit.json')
    need(file_sha(BASE14/'audit.json')==PARENT15 and all(file_sha(HERE/f)==h for f,h in ix['code'].items()),'parent')
    for k,h in ix['stages'].items():need(file_sha(BASE14/k/'local'/'index.json')==h,k)
    files15(RD,['questions.json','scores.npy'])
    for k,sh in [('p4476','cb62ea721c026533789c571578d53b2c450499c1b2c1bbc932d908dca30583fb')]+[(k,x[1]) for k,x in OLD.items()]:
        need(file_sha(BASE14.parent/k/'verification.json')==sh,k)
    for s in HIST15+['p4476/inventory']:
        d=olddir(s)
        need(file_sha(d/'index.json')==read(d.parent.parent/'verification.json')['stages'][d.parent.name]['index'],s)
    q=read(olddir(HIST15[1])/'questions.json')
    need(q['snapshot']==read(RIGHT/'offline_plan.json')['snapshot'] and q['design']['colors']==inv.HUES,'snapshot')
    return q
def stageindex15(r,full=True):
    d=r/'local';ix=read(d/'index.json');p=read(r/'offline_plan.json')
    need(ix['state']=='completed' and ix['plan']==file_sha(r/'offline_plan.json')==digest(p) and
         all(file_sha(HERE/k)==v for k,v in p['code'].items()),'receipt '+r.name)
    if full:need(ix['files']==src.inventory(d),'inventory '+r.name)
    return file_sha(d/'index.json')
def plan15(q,file,spec,deps):
    return dict(phase=4515,scope=MODE15,receipt=None,parent=PARENT15,snapshot=q['snapshot'],design=q['design'],
        code={k:file_sha(HERE/k) for k in ['p4515_base.py',Path(file).name]},spec=spec,
        inputs={r.name:stageindex15(r,full=r!=G15) for r in deps})
def stage15(root,calc,spec,deps=()):
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['local','verify']);first=parser.parse_args().action=='local'
    q=prepare15();p=plan15(q,calc.__code__.co_filename,spec,deps);d=root/'local'
    if first:root.mkdir(parents=True);b.host.freeze(root/'offline_plan.json',p);d.mkdir()
    need(read(root/'offline_plan.json')==p,'frozen')
    log=cpu_log(d) if first else lambda *a:None
    log('start',0,1);start=parent.now()
    with threadpool_limits(limits=3):
        result,rows,summary=calc(q,log)
        b.host.write(d,result,rows,summary,first=first)
    if first:save(d/'index.json',dict(state='completed',plan=digest(p),files=src.inventory(d),start=start,end=parent.now()))
    print(parent.now(),root.name,'local' if first else 'verify',len(rows),len(summary),stageindex15(root))
def book(r):return read(r/'local'/'conclusion.json')
def ci15(x,f):
    x=np.asarray(x,dtype=float);f=np.asarray(f)
    return ratio(x,np.ones(len(x)),f) if len(x) else None
def winner15(a,q):
    return grid.b.color(a.reshape(-1,16),q).reshape(a.shape[:-1])
def ref15():return book(A15)['items']
