"""Read back sealed inputs, both precisions, the old UI and the current client for P4566."""
from p4566_material import *

def verify():
    check_write(DIR,2**20)
    check(A/'final.json',PRE)
    for name,h in jsonread(A/'final.json')['files'].items():
        check((DIR/'prior' if name.startswith('frontend/') else ROOT)/name,h)
    print(clock(),'previous client and P4565 hashes OK',flush=True)
    sources()
    src=ROOT/'tests/gpt5'
    mat=jsonread(DIR/'material.json')
    check(src/'p4566_material.py',mat['script'])
    need(len(mat['rows'])==3960 and len({r['obj']for r in mat['rows']})==498,'coverage')
    ids=np.r_[0:320,1984:3960]
    for name,n in [('cuda1',3960),('precision',2296)]:
        base=DIR/name
        local=base/'local'
        idx=jsonread(local/'index.json')
        need(idx['state']=='completed',name)
        check(base/'offline_plan.json',idx['plan'])
        plan=jsonread(base/'offline_plan.json')
        need(plan['parent']==PRE and plan['offline'] and plan['phase']==4566,'parent')
        need(plan['snapshot']==jsonread(OLD/'capture/offline_plan.json')['snapshot'],'model')
        check(DIR/'material.json',plan['dependencies']['material'])
        for f,h in plan['code'].items():check(src/f,h)
        for f,h in idx['files'].items():check(local/f,h)
        log=(local/'output.log').read_text('utf-8').splitlines()
        need(all('shared_MiB' in s and 'ETA_s' in s for s in (log[0],log[-1])),'progress')
        with np.load(local/'field.npz') as data:
            s=data['score']
            need(s.shape==(n,32,11) and np.isfinite(s).all(),'scores')
            need(np.array_equal(s[:,[0,6,5,3,0]],s[:,[22,19,20,21,30]]),'restores')
            if name=='precision':
                check(DIR/'cuda1/local/index.json',plan['dependencies']['native'])
                need(np.array_equal(data['ids'],ids),'paired')
            else:
                with np.load(OLD/'capture/local/field.npz') as prev:
                    need(np.array_equal(s[-1336:,0],prev['score'][:1336,0,:11]),'prior')
                mass=data['route'][ids[:960],12,1,:,0][:,[3,17,6]].astype(float).reshape(60,2,2,2,2,3)
        print(clock(),name,'scores and restorations OK',flush=True)
    for d,key in [('atlas','atlas'),('measure','analyze'),('profiles_checked','profiles_checked')]:
        idx=jsonread(DIR/d/'index.json')
        for f,h in idx['files'].items():check(DIR/d/f,h)
        rec=idx if 'script'in idx else jsonread(DIR/d/'design.json')
        check(src/('p4566_'+key+'.py'),rec['script'])
    check(DIR/'cuda1/local/index.json',jsonread(DIR/'measure/index.json')['source'])
    with (DIR/'measure/factorial.csv').open(encoding='utf8')as fp:
        stats={(x['metric'],x['contrast']):float(x['avg'])for x in csv.DictReader(fp) if x['group']=='parts'and x['form']=='all'}
    for axis,k in [(2,'order'),(3,'distance')]:
        diff=(mass.take(0,axis)-mass.take(1,axis)).reshape(-1,3).mean(0)
        for i,val in zip([3,17,6],diff):
            need(abs(val-stats['mass'+str(i),k])<1e-9,'recompute '+k)
    for d,key in [('comparison','supplement'),('diagnostic','diagnostic')]:
        idx=jsonread(DIR/d/'index.json')
        check(src/('p4566_'+key+'.py'),idx['script'])
        check(DIR/'precision/local/index.json',idx['source'])
        if d=='comparison':check(DIR/d/'precision.bin',idx['sha'])
        else:
            check(DIR/'cuda1/local/index.json',idx['native'])
            check(DIR/d/'stats.csv',idx['result'])
    smoke=jsonread(DIR/'client/smoke.json')
    need(smoke['blocked']==403 and not smoke['overflow']and not smoke['errors']and
         all(smoke[x] for x in ['retry','refresh','precision','drill']),'client')
    for img in ('objects','contexts','gates','units','enhanced','alias','layers','effects'):
        need((DIR/'client'/(img+'.png')).stat().st_size>4096,img)
    target=DIR/'final.json'
    front=ROOT/'frontend'
    files=list(src.glob('p4566_*.*'))+list((front/'src/components/v8/colorAtlas').glob('*'))
    files+=[front/x for x in ['electron/colorAtlas.cjs','electron/main.js','electron/preload.js',
            'src/components/v8/AssocWorkbench.jsx','src/components/app/workbenchUtil.js','vite.config.mjs']]
    need(all(p.exists()for p in files),'client source')
    files+=list(DIR.rglob('*'))
    return dict(phase=4566,previous=PRE,scope='offline, paired, exploratory',
        files={p.relative_to(ROOT).as_posix():sha(p) for p in files if p.is_file()and p!=target})

if __name__=='__main__':
    result=verify()
    path=DIR/'final.json'
    if sys.argv[-1]=='local':
        with path.open('x',encoding='utf8') as f:json.dump(result,f,sort_keys=True,indent=2)
    elif sys.argv[-1]=='verify':need(jsonread(path)==result,'stale manifest')
    else:sys.exit('expected local or verify')
    print(clock(),sys.argv[-1],len(result['files']),sha(path))
