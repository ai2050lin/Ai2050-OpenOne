"""In-place verification of P4574 pack. No model or service."""
from p4574_maps import *
def audit():
    check_write(OUT,10*2**20)
    for name,expected in [('neuron1','completed'),('unit1','completed'),('precision1','failed'),('precision2','completed')]:
        d=OUT/name
        ix=jsonread(d/'local/index.json')
        need(ix['state']==expected,name)
        if expected=='completed':checkrun(name)
        else:
            check(d/'offline_plan.json',ix['plan'])
            check(d/'original.py',jsonread(d/'offline_plan.json')['code']['p4574_resolution.py'])
            need('resources' in ix['error'],'expected stop')
    pl=jsonread(D74/'protocol.json')
    check(Path(__file__).with_name('p4574_forecast.py'),pl['code'])
    for key,h in pl['inputs'].items():check(ROOT/key,h)
    q=jsonread(D74/'report.json')
    pred=np.load(D74/'predictions.npz')
    for kind in ('increment','perToken','legacy','raw','head','proxy','behavior'):
        for name,loss in q[kind]['mse'].items():
            need(abs(loss-((pred[kind+'_truth']-pred[kind+'_'+name])**2).mean())<1e-10,'loss')
    info=jsonread(A/'board.json')
    need(info['report']==jsonread(A/'report.json'),'index')
    for key,value in jsonread(ROOT70/'final.json')['files'].items():
        if key.startswith('frontend/'):check(OUT/'prior'/key,value)
    tile=np.memmap(A/'tiles.bin',mode='r',dtype='<f4',shape=(1336,20,32,13))
    need(np.array_equal(tile.transpose(1,0,2,3),np.load(FIRST/'field.npz')['rec']),'source drift')
    files=[f for f in OUT.rglob('*') if f.is_file() and f.name!='final.json']+list(Path(__file__).parent.glob('p4574*.*'))
    files+=list((ROOT/'frontend/src/components/v8/colorAtlas').glob('*.*'))+[ROOT/'frontend/electron/colorAtlas.cjs']
    need(sha(A/'board.json')in (ROOT/'frontend/src/components/v8/colorAtlas/unitField.js').read_text(encoding='utf8'),'digest')
    need(jsonread(OUT/'client/smoke.json')['errors']==[],'browser')
    doc=dict(phase=4574,evidence='local exploratory, not registration',parent=H70,files={f.relative_to(ROOT).as_posix():sha(f)for f in sorted(files)})
    dst=OUT/'final.json'
    if dst.exists():need(doc==jsonread(dst),'file drift')
    else:save(dst,doc)
    print(len(files),sha(dst),sum(f.stat().st_size for f in files))
if __name__=='__main__':audit()
