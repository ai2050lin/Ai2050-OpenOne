"""Same-host verification, raw effects, chronology, adapter integrity and recurrence replay."""
from p4585_effects import *
from p4585_cross import seeds,modes
GR=R85/'grad2/local'
def audit(partial):
    check(R83/'final.json',PRE83)
    stages=['cross1','grad1','step1','grad2','step2']+([] if partial else ['train1','reload1'])
    for tag in stages:
        d=verify85(tag);plan=jsonread(d.parent/'offline_plan.json')
        need(plan['phase']==4585 and plan['offline'] and plan['parent']==PRE83,'identity')
        for f,h in plan['code'].items():check(Path(__file__).with_name(f),h)
        check(R85/'protocol.md',plan['design']['protocol'])
        if tag!='cross1':check(MAT,plan['design']['material'])
        if tag not in ['cross1','grad1','grad2']:
            dep=GR if tag=='step2' else R85/'grad1/local'
            check(dep/'commit.json',plan['design']['commit'])
            need(jsonread(dep/'index.json')['end']<=jsonread(d/'index.json')['start'],'order')
        if tag=='step2':check(R85/'correction.md',plan['design']['fix'])
        if tag in ['train1','reload1']:check(R85/'adapter.md',plan['design']['adapter'])
    m=jsonread(MAT);sel=m['selected']
    tok=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    for i,r in enumerate(m['rows']):
        ex=m['examples'][i//12]
        need(ex[0]['family']==ex[1]['family']and ex[0]['genus']==ex[1]['genus']and ex[0]['gold']==ex[1]['gold']==9,'same')
        z=ex[(i//6)%2]
        need(r['id']==z['id']and tok.decode(r['ids'])==r['text']and tok.decode(r['ids'][r['start']:r['end']])==z['names'][i//3%2],'input')
    ff=np.load(GR/'forecast.npz');ss=np.load(R85/'combined/scores.npz')
    for key in ss.files:
        tag='step2' if key=='B19D' else 'step1'
        need(np.array_equal(ss[key],np.load(R85/tag/'local/scores.npz')[key]),key)
    old=np.load(R85/'grad1/local/kernel.npz')
    fb=np.load(R85/'grad1/local/forecast.npz')
    for arm in ARMS[:-1]:need(np.array_equal(fb[arm],ff[arm]),'unchanged '+arm)
    for key in ['B0O','B13D','embedding']:
        one,two=[t.load(f/(key+'.pt'),weights_only=True,map_location='cpu') for f in [GR,R85/'grad1/local']]
        need(all(t.equal(one[i],two[i]) for i in (one.keys() if isinstance(one,dict) else range(len(one)))),'factors')
    check(R85/'bridge.npz',jsonread(R85/'bridge.json')['file'])
    check(R85/'early.npz',jsonread(R85/'early.json')['file'])
    for a in ARMS:
        for i,feat in enumerate(['lex','hs8','true14'],1):
            need(np.allclose(np.load(R85/'bridge.npz')[a+feat],np.load(R85/'early.npz')[a+str(i)],atol=2.e-6),'bridge '+a+feat)
    for panel in jsonread(R85/'recurrence.json').values():
        for i in [1,2]:
            need((np.array(panel['EE']['seed'])[:,i]>np.array(panel['SS']['seed'])[:,i]).all() and panel['gain'][i]['ci'][0]>0,'replication')
    guard=np.load(R85/'step2/local/scores.npz')
    y=margin(guard['guard'][:,:,0].astype('f8'))-margin(guard['base'].astype('f8'))[:,None]
    need(abs(np.abs(y[:,[0,1],[6,0]]).mean()-jsonread(R85/'protected.json')['roles']['near']['absAfter']['value'])<2.e-6,'guard')
    check(R85/'step2/local/projected.npz',jsonread(R85/'step2/local/seal.json')['file'])
    k=np.load(GR/'kernel.npz')
    need({name for name in k.files if not np.array_equal(k[name],old[name])}=={'B%dD'%j for j in (3,7,11,15,19)},'changed')
    need((np.load(GR/'scores.npy')[::3].argmax(1)==9).all(),'FP32')
    for name in k.files:
        if name=='restricted':continue
        data=k[name].astype(float)
        matrices=data/np.sqrt(np.diagonal(data,axis1=1,axis2=2)[:,:,None]*np.diagonal(data,axis1=1,axis2=2)[:,None,:])
        need(np.linalg.eigvalsh(matrices).min()>-1.e-4,'PSD '+name)
    for name in ARMS:
        mat=k[name][sel]
        for i in (0,1):
            j=i if name=='restricted'else i*6
            val=mat[:,j,:].astype('f8')*.5/mat[:,j,i*6,None]
            need(np.allclose(val,ff[name][:,i],atol=1.e-6),'commit')
        # Score outside the optimization question without role reordering.
        mask=np.ones((2,12),bool);mask[0,0]=mask[1,6]=False
        pred=ff[name][:,mask]
        a=margin(ss[name].astype('f8'))
        for tag,v in [('positive',a[:,:,0]-margin(ss['base'].astype('f8'))[:,None]),('central',(a[:,:,0]-a[:,:,1])/2)]:
            y=v[:,mask];r=1-((pred-y)**2).sum()/(y*y).sum()
            need(abs(r-jsonread(R85/'single.json')[name][tag]['R'])<2.e-5,'forecast')
    for num,root in enumerate([EV,R83/'axis2/local']):
        for tnum,metric in enumerate(['metric.npz','transfermetric.npz']):
            data=np.load(root/metric);i=labels.index('self_joint')
            expected=np.column_stack([data['h'][:,i],data['v'][:,:,i]])
            result=np.load(R85/'cross1/local'/f'4583_{["SS","EE"][num]}_{tnum}.npy')
            err=np.max(abs(expected.sum(0)-result.sum(0))/expected.sum(0))
            print('matched seed relative SSE drift',num,tnum,err);need(err<.001,'replay')
    print('verified',len(m['rows']),'inputs,',len(k.files)-1,'Gram arrays and 8 effect scores')
    if partial:return
    saved=t.load(R85/'train1/local/adapter3.pt',map_location='cpu',weights_only=True)
    need(len(saved['A'])==208 and t.isfinite(saved['A']).all()and t.isfinite(saved['B']).all(),'adapter')
    need(jsonread(R85/'reload1/offline_plan.json')['design']['reload']==sha(R85/'train1/local/adapter3.pt'),'reload')
    sc=np.load(R85/'reload1/local/scores.npz');hits=jsonread(R85/'adaptation.json')
    need(np.allclose(sc['base'],ss['base'],atol=.0005),'drift')
    for i,key in enumerate(ARMS85):
        y=sc['arm'][i].argmax(-1);orig=sc['base'].argmax(-1)
        goal=[np.isin(np.arange(12),np.array(target)+6*j)for j in [0,1]]
        ok=np.stack([np.all(np.where(goal[j],y[:,j]==1,y[:,j]==orig),1)for j in [0,1]],1)
        need(hits[key]['actual']['changesTotal']==int(((y!=orig[:,None]) & ~np.stack(goal)[None]).sum()),'damages')
        need(hits[key]['actual']['both']==int(ok.all(1).sum())and hits[key]['actual']['one']==int(ok.sum()),'both')
    print('Checked frozen base, independent arms, recharge and dual protection')
def finish():
    dest=R85/'final.json'
    paths=[z for z in R85.rglob('*')if z.is_file()and z!=dest]+list(Path(__file__).parent.glob('p4585*.*'))
    meta=dict(phase=4585,files={z.relative_to(ROOT).as_posix():sha(z)for z in sorted(paths)},parent=PRE83,scope='offline exposed panels, same host verification only')
    if dest.exists():need(jsonread(dest)==meta,'final')
    else:save(dest,meta)
    print(len(paths),sum(z.stat().st_size for z in paths),sha(dest))
if __name__=='__main__':
    audit(sys.argv[-1]=='partial')
    if sys.argv[-1]=='finish':finish()
