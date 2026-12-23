"""P4582 local verification of causal order, code, held input and recomputed ratios."""
from p4582_stats import *
def verify():
    import datetime
    for folder in (DEV,ENTRY,TEST):
        x=jsonread(folder/'index.json')
        need(x['state']=='completed','state')
        for n,h in x['files'].items():check(folder/n,h)
        src=folder.parent/'offline_plan.json'
        check(src,x['plan'])
        for n,h in jsonread(src)['code'].items():check(Path(__file__).with_name(n),h)
    testplan=jsonread(TEST.parent/'offline_plan.json')
    check(PRED/'commit.json',testplan['design']['commit'])
    commit=jsonread(PRED/'commit.json')
    check(R82/'material-review.txt',commit['review'])
    need(datetime.datetime.fromisoformat(commit['time'])<datetime.datetime.fromisoformat(jsonread(TEST/'index.json')['start']).replace(tzinfo=None),'chronology')
    need(testplan['design']['panel']==p,'panel')
    prev=jsonread(T80.parent/'offline_plan.json')['design']['bank']
    ids={a['id']for a in prev['plants']}
    past=jsonread(R82/'quick.json')
    check(R82/'quick.json',p['screen'])
    words=set(past['hits'])
    ids.update(past['codes'])
    need(not ids.intersection(a['id']for a in pl) and all(t.lower()not in words for a in pl for t in a['names']),'overlap')
    need(len(set(t for a in pl for t in a['names']))==2*N,'names')
    for i,a in enumerate(pl[:p['stats']['pairs']*2]):
        c=pl[i^1]
        need(c['genus']==a['genus']and a['family']==c['family']and c['id']!=a['id'],'pair')
        for u in (0,1):
            need(not set(a['token'][u])&(set(a['token'][1-u])|set(c['token'][1-u])),'shared')
    t=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    for i,r in enumerate(rows):
        need(r['plant']==i//4 and r['form']==(i//2)%2 and r['frame']==i%2,'order')
        need(t.decode(r['ids'])==p['prefix'][i%2]+pl[i//4]['names'][(i//2)%2]+p['suffix'][i%2],'text')
    v=un(np.load(TEST/'v.npy')).astype(float)
    expected=np.stack([v[:,0],v[:,0]-v[:,1]],1)
    data=jsonread(OUT/'summary.json')
    for k in keys:
        f=PRED/(k+'.npy')
        check(f,commit['files'][f.name])
        err=(np.load(f).reshape(expected.shape)-expected)**2
        for lab,sel in [('both',keep[id0]),('A',keep[id0]&(frame==0)),('B',keep[id0]&(frame==1))]:
            a=err[sel].sum((0,2))
            if k=='position':globals()['base'+lab]=a
            r=1-a/globals()['base'+lab]
            need(np.allclose(r,[data['prediction'][lab][tag][k]['value']for tag in ('V','D')],atol=2e-6),'score')
    y=np.load(TEST/'score.npy').reshape(N,2,2,11,11).astype(float)
    e=np.var(y-y[:,:,:,9:10],axis=-1)
    for u in range(2):
        for f in range(2):
            sel=keep&paired&same&ok[:,1-u]
            loss=e[sel,u,f].sum(0)
            obj=data['causal'][f'form{u}frame{f}']
            need(np.allclose([obj[a]['value']for a in ARMS82],1-loss[:9]/loss[0]),'causal')
    print('checked chronology, exact names, disjoint controls, 66 predictions and 36 effects')
def finish():
    dest=R82/'final.json'
    paths=[v for v in R82.rglob('*')if v.is_file() and v!=dest]+list(Path(__file__).parent.glob('p4582*.*'))
    docs={x.relative_to(ROOT).as_posix():sha(x)for x in sorted(paths)}
    meta=dict(phase=4582,files=docs,parent=PRE80,scope='local, verification on same workstation, reserve excluded')
    if not dest.exists():save(dest,meta)
    else:need(meta==jsonread(dest),'hash')
    print(len(paths),sum(x.stat().st_size for x in paths),sha(dest))
if __name__=='__main__':
    verify()
    if sys.argv[-1]=='finish':finish()
