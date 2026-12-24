from p4593_heads import *
import json
def audit(stage):
    d,p=start('test1');cal=verified('cal2');fd=verified(stage)
    doc=jsonread(D/'panel.json');check(D/'protocol.md',doc['design'])
    code=jsonread(D/'seal.json');check(Path(__file__).with_name('p4593_seal.py'),code['code'])
    old=jsonread(D92/'panel.json')['groups'];excluded={v for g in old for v in g['ids']}
    rows=doc['rows'];o=doc['sets'];ct=np.array(doc['cases'])
    need(not excluded.intersection(v['id']for v in rows[144:]),'identity')
    need(not {g['family']for g in old if g['split']=='dev'}.intersection(g['family']for g in o) and len({g['family'] for g in o})==30,'families')
    tk=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    for r in rows:need(tk.encode(r['text']).ids==r['ids'] and r['start']==5 and r['end']+7==len(r['ids']),'tokens')
    for i,q in enumerate(ct[48:]):
        t=[rows[j]for j in q]
        need([int(v['form']!=t[0]['form'])for v in t]==[0,1,1,0,0,1]and all(t[j]['id']==t[j+1]['id']for j in [0,2,4]) and {v['id']for v in t}==set(o[i//12]['items']),'layout')
    need(np.array_equal(np.load(cal/'cases.npy'),ct[:48]),'cal')
    need(np.max(abs(np.load(cal/'local8.npy')[:,:6]-np.load(verify92('dev1')/'local8.npy')[-1728:]))<.0002,'cal replay')
    W,W2=train()
    need(np.max(abs(W-p['W']))<1.e-10 and np.max(abs(W2-p['W2']))<1.e-10,'W')
    y=cent(np.load(d/'scores.npz')['y'].astype(float).reshape(360,6,6,11))
    h=np.eye(3)-np.ones((3,3))/3
    for i,(a,c) in enumerate(swaps):
        r=y[:,a][:,:,c]
        x=np.stack([r[:,u,v]-r[:,0,0]for u in range(6)for v in range(6)if min(u,v)<3],1)
        estimate=np.einsum('njc,jk->nkc',x,W).reshape(360,3,3,11)+r[:,:1,:1]
        e=(r[:,3:,3:]-estimate).transpose(0,3,1,2)
        t=jsonread(D/'competition.json')['models'][str(i)]['W']
        need(abs((e*e).mean()-t['total'])<1e-9 and abs(np.mean((h@e@h)**2)-t['inter'])<1e-9,'held')
        need((estimate.argmax(-1)==r[:,3:,3:].argmax(-1)).sum()==t['correct'],'top')
    A,a,B,amp=read(d);g=local(d,8)
    v=a.reshape(360,6,-1)@B.reshape(360,6,-1,11).transpose(0,2,1,3).reshape(360,-1,66)
    need(abs(cent(v.reshape(360,6,6,11))-g[1]).max()<.0002,'B8')
    r=jsonread(D/'trace.json')
    need(abs(sum(r['steps'][str(l)]['step']for l in range(8,40))-1)<1.e-4,'sum')
    rr=np.load(d/'scores.npz');base=rr['full'][ct[48:,0]]
    need(abs(base-rr['y'][::36]).max()<.0002 and rr['dose'][:,:,3].max()<.001,'RR')
    c0=np.load(fd/'causal.npz');z=c0['y'];f=jsonread(D/'follow.json')
    need(abs(cent(z[0].astype(float))-y.reshape(30,12,6,6,11)[:,:2].reshape(z[0].shape)).max()<.0002,'replay')
    for name,v in zip(['original','five','random','up','gate'],z):
        e=cent(v.astype(float));m=linear(e,W)-e[:,3:,3:]
        need(abs((m*m).mean()-f['arms'][name]['mse'])<1.e-9,'follow')
    html=(D/'head-piece.html').read_text('utf8')
    data=json.loads(html.split('const data=')[1].splitlines()[0])
    s=np.load(D/'massHeadPiece.npz')
    for j,i in enumerate([36,37,42,43]):
        a=s['signed'][i];z=np.array(data[j+1]['h'])
        need(np.max(abs(z[:5]-100*a[[39,19,36,22,38],:s['length'][i]]/s['den'][i]))<=.00051,'display')
    stamps={};end=''
    for tag in ['cal1','cal2','test1',stage]:
        path=D/tag/'local/index.json';j=jsonread(path)
        need(j['start']>end,'order');end=j['end']
        stamps[tag]=dict(state=j['state'],start=j['start'],end=end,index=sha(path))
    paths=[*Path(__file__).parent.glob('p4593_*.py'),*[p for p in D.rglob('*')if p.is_file()and p.name!='final.json']]
    files={v.resolve().relative_to(ROOT).as_posix():sha(v)for v in sorted(paths)}
    print(len(files),sum(v.stat().st_size for v in paths),stamps)
    if 'final' in sys.argv:
        f=D/'final.json'
        if not f.exists():
            need((D/'README.md').exists(),'report')
            save(f,dict(time=clock(),phase=4593,offline=True,official=False,stages=stamps,files=files))
        need(jsonread(f)['files']==files,'audit')
        print(sha(f))
if __name__=='__main__':audit(sys.argv[1])
