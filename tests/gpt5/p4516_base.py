"""P4516. Reuse fixed P4515 right-aligned identities and regroup only with audited keys."""
from p4515_challenge import *
from p4515_screen import load15
import json,zipfile,os,traceback,sys
ROOT16=R15.parent/'p4516'
A16=ROOT16/'roster';G16=ROOT16/'field';D16=G16/'local'
C16=ROOT16/'behavior';L16=ROOT16/'layers';T16=ROOT16/'transfer'
H16='2a29f996bfad164b180c559a1bca18df08341d95f913ddb7b7bc10776f479e2e'
def prior16():
    check_write(ROOT16,6*2**30)
    need(file_sha(R15/'audit.json')==H16,'prior audit')
    p=read(R15/'audit.json')
    need(all(file_sha(HERE/k)==v for k,v in p['code'].items()),'prior code')
    for k,h in p['stages'].items():need(file_sha(R15/k/'local/index.json')==h,k)
    q=prepare15()
    for d in [OD,DG,RD]:files15(d,['questions.json','scores.npy'])
    for d in [A15,V15]:stageindex15(d)
    need(inv.mat.ident()['snapshot']==q['snapshot'] and file_sha(grid.parent.MDL/'tokenizer.json')==q['snapshot']['hashes']['tokenizer.json'],'snapshot')
    return q
def bundle16():
    r=read(OD/'questions.json');s=read(DG/'questions.json');items=[v for v in ref15() if v['screen']]
    indices=np.array([v['i']for v in r[::6]])
    a=[items[i] for i in indices]
    need(len(a)==len(set(indices))==616 and len({v['genus'] for v in a})==109,'same roster')
    rows=[]
    for j,i in enumerate(indices):
        for u in range(2):
            x=s[i*4+2+u];y=r[j*6+4+u];v=items[i]
            need(x['code']==y['code']==v['code'] and x['name']==y['name']==['taxon','common'][u] and x['text'].endswith(SUFFIX) and y['order']=='PN' and y['text'].endswith(SLOT),'identity')
            rows.append([x,y])
    return a,rows,indices,s,r
def base16(l=None,bundle=None):
    a,rows,ix,s,r=bundle or bundle16()
    x=load15(s,l);z=x[4*ix[:,None]+[2,3]];del x
    w=retrieve15(r,l)[6*np.arange(len(a))[:,None]+[4,5]]
    return np.stack([z,w],2) # species, register, form, [positions, channel] or logits
def check16(root,full=True):
    p=read(root/'offline_plan.json');d=root/'local';ix=read(d/'index.json')
    need(ix['state']=='completed' and ix['plan']==file_sha(root/'offline_plan.json')==digest(p) and p['parent']==H16,'index '+root.name)
    need(all(file_sha(HERE/k)==v for k,v in p['code'].items()),'source '+root.name)
    if full:need(ix['files']==src.inventory(d),'inventory '+root.name)
    return file_sha(d/'index.json')
def plan16(q,name,spec,deps,extra=()):
    return dict(phase=4516,scope=MODE15,receipt=None,parent=H16,snapshot=q['snapshot'],design=q['design'],
        code={k:file_sha(HERE/k) for k in ['p4516_base.py',Path(name).name,*extra]},spec=spec,
        inputs={r.name:check16(r,r!=G16) for r in deps},exposure='P4515 previously opened. Alias and generic baselines are diagnostic. English flower only. No weight changes.')
def begin16(root,p,first):
    d=root/'local'
    if first:root.mkdir(parents=True);b.host.freeze(root/'offline_plan.json',p);d.mkdir()
    need(read(root/'offline_plan.json')==p,'plan '+root.name)
    return d,dict(start=parent.now(),plan=digest(p),state='failed')
def end16(d,ix):
    ix.update(end=parent.now(),files=src.inventory(d));save(d/'index.json',ix)
def csv16(d,fn,rows,first):
    import io
    if not rows:return
    stream=io.StringIO(newline='')
    w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows);path=d/fn;data=stream.getvalue().encode('utf-8-sig')
    if first:path.write_bytes(data)
    need(path.read_bytes()==data,fn)
def stage16(root,calc,spec,deps=(),extra=()):
    need(sys.argv[1:] in [['local'],['verify']],'action');first=sys.argv[1]=='local'
    q=prior16();p=plan16(q,calc.__code__.co_filename,spec,deps,extra)
    d,ix=begin16(root,p,first);log=cpu_log(d) if first else lambda *a:None
    try:
        log('start',0,1)
        with threadpool_limits(limits=3):
            res,rows,summary=calc(q,log)
            if first:save(d/'conclusion.json',res)
            need(read(d/'conclusion.json')==res,'analysis')
            csv16(d,'cases.csv',rows,first);csv16(d,'pairs.csv',summary,first)
        ix['state']='completed';log('done',1,1)
    except BaseException:
        ix['error']=traceback.format_exc();raise
    finally:
        if first:end16(d,ix)
    print(parent.now(),root.name,'local' if first else 'verify',len(rows),len(summary),check16(root),flush=True)
def readcsv16(root,file='cases.csv'):
    with (root/'local'/file).open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def names16(a):
    return ' '.join(inv.HUES[int(i)] if i>=0 else '?' for i in np.asarray(a).ravel())
def ci16(x,f):
    x=np.asarray(x,dtype=float)
    if not len(x):return None
    w=draw14(np.asarray(f));v=(w@x)/w.sum(1)
    return [float(v[0]),*np.quantile(v[1:],[.025,.975]).tolist()]
