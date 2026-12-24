"""P4590 local checks. No model launch or center activity."""
from p4590_compare import *
import json
def audit():
    stages=['path1','kv1','clamp1','order1','dose1']
    hashes={};last='';snap=ix['snapshot']
    for k in stages:
        d=verify90(k);i=jsonread(d/'index.json');plan=jsonread(d.parent/'offline_plan.json')
        need(i['start']>last and plan['snapshot']==snap and plan['choices']==ix['choices'],'snapshot/order')
        last=i['end'];hashes[k]=sha(d/'index.json')
        if k!='path1':
            check(D/dict(kv1='exchange.md',clamp1='clamp.md',order1='order.md',dose1='dose_seal.json')[k],plan['design']['plan'])
    r=lambda name:jsonread(D/(name+'.json'))
    arr=lambda name:np.load(D/(name+'.npz'))
    seal=r('seal');check(TR/'index.json',seal['source']);check(D/'formula.md',seal['formula']);check(D/'pred.npz',seal['pred'])
    z=r('dose_seal');need(z['time']<r('dose1/local/index')['start'],'dose seal')
    for k,v in z['files'].items():check(D/k,v)
    panel=r('panel');a=r('atlas');rr=panel['rows']
    check(D/'atlas.json',panel['atlas']);check(BE,a['source']);check(P89/'pool.json',a['prior'])
    tk=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    need(len(rr)==500 and not set(fam9)&{u['family']for u in doc['train']},'split')
    for i,u in enumerate(rr):
        t=panel['test'][i//4]
        need(tk.encode(u['text']).ids==u['ids']and u['id']==t['id'] and u['form']==(i//2)%2 and u['frame']==i%2 and u['ids'][5:-7]==t['token'][u['form']],'text')
    old=jsonread(P89/'pool.json')['rows'];votes=np.load(BE)['obs'][...,:11].argmax(-1)
    for u in old:
        ids=[j for j,v in enumerate(old)if v['clean']and v['genus']==u['genus']and v['id']!=u['id']]
        w=a['loo'][u['id']];need(w['n']==len(ids),'support')
        if ids:need(w['votes']==np.bincount(votes[ids].ravel(),minlength=11).tolist(),'votes')
    d=D/'path1/local';truth=goals(d,rr);mask=valid(rr);p=arr('pred');loss=arr('loss');piece=np.where(mask)[0]
    for k,v in truth.items():
        for j,m in enumerate(r('predict')[k]['models']):
            q=sl if k in ['natural','sens']else np.where((piece%2==1)&(piece<N*4))[0]
            err=np.mean((v[q]-p[m+'_'+k])**2,1)
            if k not in ['natural','sens']:
                err=np.bincount(piece[q]//4,weights=err)/np.bincount(piece[q]//4)
            need(np.allclose(err.reshape(N,-1).mean(1),loss[k][j],rtol=2e-5,atol=1e-8),k)
    raw=arr('path1/local/scores');kv=arr('kv1/local/scores');cases=r('kv1/local/cases')
    need(len(cases)==2144 and np.array_equal(raw['full'],kv['full']),'kv')
    y=kv['y'];idc=np.array([v['recipient'] for v in cases])
    rec=4*E[:,None]+np.arange(4)
    cells={}
    for key in ('cut','mid','late','RR','RT','RW','TT','TW','WT','WW'):
        ids=np.array([v['arm']==key for v in cases])
        need(np.array_equal(idc[ids],rec.ravel()),'case')
        cells[key]=y[ids].reshape(-1,4,11).astype(float)
        if len(key)==2:
            for pos,src in enumerate(['K','V']):
                expected={'R':rec,'T':rec^2,'W':4*W[:,None]+(np.arange(4)^2)}[key[pos]]
                need(np.array_equal(expected.ravel(),np.array([v[src]for v in cases])[ids]),'donor')
    drift=abs(cells['RR']-raw['full'][rec]).max()
    need(drift<.0002 and kv['dose'][:,:,5].max()<.001,'replay')
    J=cells['TT']+cells['WW']-cells['WT']-cells['TW']
    delta=np.array([x[:,a]-x[:,b]for x,a,b in zip(J,label[E],ref[E])])
    eff=r('effects');need(abs(delta.mean()-eff['groups']['catalog_all']['J']['ci'][0])<1e-7,'interaction')
    v=arr('projection')
    need(abs(v['parts'].sum((1,2))-v['target']).max()<.002,'projection')
    cx=arr('clamp1/local/scores');s=cent(cx['normal1'].astype(float)-cx['normal-1'])
    for k in ('gate','up','both','attention'):
        u=cent(cx[k+'1'].astype(float)-cx[k+'-1'])
        need(abs(1-(s*u).sum()/(s*s).sum()-r('clamp')[k]['loss'][0])<1e-8,k)
    dz=arr('dose1/local/scores')['y'].astype(float);ps=arr('dose_pred')
    err=lambda k:np.mean((cent(dz[1]-dz[0])-ps[k][0])**2)
    best=min(err(k)for k in ('zero','form','last','bag','scaled'))
    need(abs(1-err('26')/best-r('dose')['0.0']['models']['26']['gain'][0])<1e-8,'dose')
    html=(D/'sage-rescue.html').read_text(encoding='utf8');table=json.loads(html.split('const rows=')[1].splitlines()[0])
    need(len(table)==14 and chr(92)+'n'not in html,'display')
    palette='黑蓝棕灰绿橙粉紫红白黄'
    order=arr('order1/local/scores');oarms=np.array([v['arm']for v in r('order1/local/cases')])
    lost=(raw['full'][rec].argmax(-1)==label[E,None])&(cells['cut'].argmax(-1)!=label[E,None])
    j=np.where(E==ix9['SAEL6'])[0][0]
    for row,key in zip(table,['full','cut','mid','late','RT','RW','TW','WT','TT','WW','R00','R10','R01','R11']):
        z0=cells.get(key)
        if z0 is None:z0=raw['full'][rec]if key=='full'else order['y'][oarms==key].reshape(-1,4,11)
        cl=z0.argmax(-1)
        need(row[1]==''.join(palette[k]for k in cl[j])and(key=='full'or row[2]==int(((cl==label[E,None])&lost).sum())),'readout')
    frozen=[*Path(__file__).parent.glob('p4590_*.py'),*[q for q in D.rglob('*')if q.is_file()and q.name!='final.json']]
    files={q.resolve().relative_to(ROOT).as_posix():sha(q)for q in sorted(frozen)}
    if (D/'final.json').exists():need(r('final')['files']==files,'frozen manifest differs')
    else:save(D/'final.json',dict(time=clock(),phase=4590,official=False,offline=True,stages=hashes,files=files))
    print('local OK',len(files),sha(D/'final.json'))
if __name__=='__main__':audit()
