"""Local-only verification, including old frontend bytes, full data summaries and both sources."""
from p4570_analyze import *
from p4570_focus import TAGS
def verify():
    check_write(ROOT70,16*2**20)
    d,z,h=load('cross1')
    for name,digest in jsonread(U/'final.json')['files'].items():
        check((ROOT70/'prior'if name.startswith('frontend/')else ROOT)/name,digest)
    print(clock(),'P4569 source and prior client verified',flush=True)
    for folder in ('analysis','readout'):
        folder=ROOT70/folder
        idx=jsonread(folder/'index.json')
        if folder==R:
            for key,digest in idx['files'].items():check(R/key,digest)
            check(Path(__file__).with_name('p4570_analyze.py'),idx['code'])
        else:
            check(R/'board.json',idx['board'])
            check(folder/'query.csv',idx['csv'])
            check(Path(__file__).with_name('p4570_readout.py'),idx['script'])
    doc=jsonread(R/'board.json')
    q=ROOT70/'query1/local';qid=jsonread(q/'index.json')
    check(q/'index.json',doc['querySource']);check(d/'index.json',doc['source'])
    check(q.parent/'offline_plan.json',qid['plan'])
    qp=jsonread(q.parent/'offline_plan.json')
    need(qp['offline']and qp['design']['arms']==TAGS and qp['snapshot']==jsonread(d.parent/'offline_plan.json')['snapshot'],'query identity')
    for key,s in qp['code'].items():check(Path(__file__).with_name(key),s)
    for key,s in qid['files'].items():check(q/key,s)
    need(sha(R/'board.json') in (ROOT/'frontend/src/components/v8/colorAtlas/cross.js').read_text('utf8'),'view version')
    att=z['attention'];pos=z['position'];cnt=0
    with (R/'tiles.bin').open('rb') as f:
        for i,row in enumerate(doc['rows']):
            buf=f.read(54112)
            need(hashlib.sha256(buf).hexdigest()==row['sha'],'sha')
            val=np.frombuffer(buf,'<f4')
            need(np.array_equal(val[:88].reshape(8,11),pos[:,i])and np.array_equal(val[88:].reshape(12,40,7,4),att[:,i]),'indices')
            need(row['ids']==inputs[i]['ids'][18:],'id')
            cnt+=1
        need(cnt==1336 and not f.read(1),'row count')
    scores=z['score'];qs=np.load(q/'field.npz')['score']
    prev=np.load(src/'score.npy')
    need(np.array_equal(scores[:,:3],prev[:,[0,1,5]])and np.array_equal(qs[:,[0,1,2,12]],scores[:,[1,20,1,26]]),'replays')
    need(not np.any(pos[:,:,0]),'causality')
    snap=np.load(R/'owners.npz')
    def center(v):
        v=v[:,:,:11].astype(float)
        return v-v.mean(-1,keepdims=True)
    s=center(scores);qv=center(qs)
    den=np.square(s[:,0]-s[:,1]).sum(1)
    def aggregate(v,ids):
        bygen=[v.reshape(334,4,-1)[ids&(genus==g)].mean((0,1)) for g in np.unique(genus[ids])]
        return np.mean(bygen,axis=0)
    for key in ['matched','all','strict','equal','raw']:
        mask=snap[key]
        er=np.square(s-s[:,0:1]).sum(2)
        g=1-aggregate(er,mask)/aggregate(den,mask)
        rows=doc['panels'][key+'-both']
        need(np.allclose(g,[r['G']for r in rows[:30]],atol=1.e-10),'G')
        ids=np.repeat(mask,4)
        count=((scores[:,:,:11].argmax(2)==np.repeat(gold,4)[:,None])&((scores[:,:,:11]==scores[:,:,:11].max(2,keepdims=True)).sum(-1)==1))[ids].sum(0)
        need(np.array_equal(count,[r['correct']for r in rows[:30]]),'count')
    mask=snap['all']
    gd=1-aggregate(np.square(qv-s[:,0:1]).sum(2),mask)/aggregate(den,mask)
    need(np.allclose(gd,[doc['query']['both'][key]['value']for key in TAGS]),'Q G')
    dd=qv[:,3]-qv[:,2]
    ref=dd[np.arange(len(dd))^1]
    sw=qv[:,5]-qv[:,4]
    sw_gain=1-aggregate((sw-ref)**2,mask).sum()/aggregate((dd-ref)**2,mask).sum()
    need(abs(sw_gain-doc['query']['both']['switchQ']['value'])<1.e-9,'Q change')
    forecast=ROOT70/'forecast'
    check(Path(__file__).with_name('p4570_predict.py'),jsonread(forecast/'plan.json')['code'])
    need(np.allclose(np.load(forecast/'forecast.npz')['truth'].reshape(1336,3,11),s[:,[20,19,18]]-s[:,1:2]),'target')
    smoke=jsonread(ROOT70/'client/smoke.json')
    need(smoke['blocked']==403 and smoke['retry']and smoke['refresh']and not smoke['errors']and smoke['overflow']<3,'browser')
    for name in ('matrix','middle','positions','queries'):need((ROOT70/'client'/(name+'.png')).stat().st_size>20000,'screen')
    paths=list(ROOT70.rglob('*'))+list((ROOT/'tests/gpt5').glob('p4570_*.*'))
    paths+=list((ROOT/'frontend/src/components/v8/colorAtlas').glob('*'))
    paths+=[ROOT/k for k in jsonread(U/'final.json')['files']if k.startswith('frontend/')]
    return dict(phase=4570,parent=H69,evidence='local exploratory reuse',files={x.relative_to(ROOT).as_posix():sha(x)for x in paths if x.is_file() and x!=ROOT70/'final.json'})
if __name__=='__main__':
    result=verify()
    f=ROOT70/'final.json'
    if sys.argv[-1]=='local':
        with f.open('x',encoding='utf8')as w0:json.dump(result,w0,sort_keys=True,indent=2)
    need(jsonread(f)==result,'seal')
    print(clock(),sys.argv[-1],len(result['files']),sha(f))
