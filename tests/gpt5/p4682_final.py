"""Offline verification of the frozen experiments, primary contrasts and aligned report."""
from p4682_panel import *
from PIL import Image
check_write(B,1<<20)
for f in ['seal','retry','supplement','map_lock','input_lock']:
    old.verify(B/(f+'.json'))
for tag in models:
    for tail in ['t','','l','i']:
        stage=B/(tag[0]+tail)
        plan=read(stage/'plan.json')
        assert plan['tag']==tag and plan['seal']==sha(B/'seal.json') and plan['offline']
        audit=read(stage/'audit.json')
        assert max(audit['errors'].values())<.005
        for f,h in read(stage/'done.json').items():assert sha(stage/f)==h,f
        print(stage.name, audit['n'],max(audit['errors'].values()),audit['peak_host'],(stage/'progress.log').read_text('utf8').splitlines()[-1])
    check=read(B/f'{tag}_check.json')
    assert max(check['cpu'].values())<.005
    p=read(B/f'{tag}_late.json')
    rows=read(B/f'{tag}_test.json')
    z=dict(np.load(B/(tag[0]+'l')/'arms.npz'))
    q=read(B/f'{tag}_summary.json')
    def lead(k,i):
        v=z[k][i].tolist()
        value=v.pop(rows[i]['goal'])
        return value-max(v)
    assert len(rows)==704 and q['n']==512
    extra=read(B/f'{tag}_input.json')
    src=dict(np.load(B/(tag[0]+'i')/'arms.npz'))
    assert all(np.max(abs(src[k]-z[k]))<.005 for k in ['both','base'])
    for k,v in src.items():
        assert int((v[:512].argmax(1)==[r['goal'] for r in rows[:512]]).sum())==extra['all']['wins'][k]
    with open(B/f'{tag}_units.csv',encoding='utf-8-sig') as f:
        assert sum(abs(float(r['activity'])/float(r['control_activity'])-1)<=.05 for r in csv.DictReader(f))==sum(extra['nMatch'])
    for key in z:
        a=np.array([lead(key,i) for i in range(512)])
        assert np.isfinite(a).all()
        assert abs(a.mean()-p['branches'][key]['m'][0])<1e-5
        assert int((a>0).sum())==p['branches'][key]['n']
    for name,x,y in [('overEarly','both','bridge'),('overLate','both','late'),('cut','ctrl','cut'),('keep','keep','ctrlkeep')]:
        assert abs(p['tests'][name]['estimate'][0]-np.mean([lead(x,i)-lead(y,i) for i in range(512)]))<1e-5
    atlas=read(B/f'{tag}_atlas.json')
    assert all(abs(sum(a['fraction'])-1)<1e-6 for a in atlas['different']['layers'][1:])
    for suffix,n in [('_cases',704),('_late',704),('_units',1024),('_trace',704)]:
        with open(B/f'{tag}{suffix}.csv',encoding='utf-8-sig') as f:assert len(list(csv.DictReader(f)))==n
    with open(B/f'{tag}_trace.csv',encoding='utf-8-sig') as f:
        trace=list(csv.DictReader(f))
    with open(B/f'{tag}_cases.csv',encoding='utf-8-sig') as f:
        case=list(csv.DictReader(f))
    for i,row in enumerate(trace):
        assert row['text']==rows[i]['text'] and int(row['donor'])==i^4
        assert abs(float(row['joint_both'])-lead('both',i))<.00001
        assert abs(float(row['forecast20_bridge'])-float(case[i]['predMargin']))<.00001
with open(B/'aligned.csv',encoding='utf-8-sig') as f:assert len(list(csv.DictReader(f)))==704
for picture in B.glob('*.png'):Image.open(picture).verify()
target=B/'final.json'
files=sorted([p for p in B.rglob('*') if p.is_file() and p!=target]+list(code.glob('p4682_*.py')))
if not target.exists() and '--seal' in sys.argv:
    assert (B/'README.md').exists()
    write(target,dict(phase=4682,time=time.strftime('%F %T'),offline=True,weights_changed=False,
         n=len(files),size=sum(f.stat().st_size for f in files),files={f.relative_to(ROOT).as_posix():sha(f) for f in files}))
if target.exists():
    doc=read(target)
    assert set(doc['files'])=={f.relative_to(ROOT).as_posix() for f in files}
    for f,h in doc['files'].items():assert sha(ROOT/f)==h,f
    print('checked',doc['n'],doc['size'],sha(target))
