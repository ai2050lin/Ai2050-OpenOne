"""Check local integrity and recompute primary signs, projections, forecast and case counts."""
from p4588_stats import *
def audit():
    check88()
    d=D/'edge1/local';ix88=jsonread(d/'index.json')
    check(d/'index.json','f9104263abb6a0cf9bf64231387f5f9b11d70512cdb5820505fcbe97cbf2019d')
    check(d.parent/'offline_plan.json',ix88['plan'])
    plan=jsonread(d.parent/'offline_plan.json')
    for key,h in plan['code'].items():check(Path(__file__).with_name(key),h)
    check(QQ,sel['questions']);check(b.MODEL/'tokenizer.json',sel['tokenizer'])
    for file,h in ix88['files'].items():check(d/file,h)
    for k,suffix in [('protocol','.md'),('selection','.json')]:check(D/(k+suffix),plan['design'][k])
    raw=np.load(d/'scores.npz');z=raw['y'];ii={tuple(x):j for j,x in enumerate(raw['idx'])}
    need(np.array_equal(z[:,0],z[:,-1]) and len(ii)==416,'recombination')
    for i,j,f in ii:
        need(0<sel['split'][str(i)][j]<len(plants[i]['token'][j]),'empty span')
        need(len(bank['sets'][f][i*4+2*j]['ids'])==bank['sets'][f][i*4+2*j]['pos'][6]+7,'query')
    result=jsonread(D/'results.json')
    raw77=oldscore()[:,:,:,0,1,0]
    out=[];tally=Counter()
    for p in pairs:
        need(not set(x['id']for x in plants).intersection(p['ref']),'reference')
        need(p['share']>.5 and p['major']==gold[p['c']] and p['rare']==gold[p['e']],'labels')
        def margins(i):
            return np.array([[z[ii[i,j,f],:,p['rare']].astype(float)-z[ii[i,j,f],:,p['major']] for f in range(2)]for j in range(2)])
        out.append([margins(p['e']),margins(p['c'])])
    a,b0=np.moveaxis(out,1,0)
    base=np.load(D/'effects.npz')
    for k,x in [('mE',a),('mC',b0),('delta',a-b0)]:need(np.array_equal(x,base[k]),'scores')
    for k,idx in [('G',[0,1]),('S',[0,2]),('J',[0,1,2,3])]:
        x=a[:,0,:,idx[0]]-a[:,0,:,idx[1]]
        if len(idx)>2:x+=a[:,0,:,3]-a[:,0,:,2]
        need(abs(x.mean()-result['E'][k]['latin']['value'])<1e-7,'effect')
        group=np.array([x[fp==f].sum()for f in ff])*(1 if k=='S' else -1)
        p=sum(np.dot(g,group)>=group.sum()-1.e-8 for g in itertools.product([-1,1],repeat=len(ff)))/2**len(ff)
        need(abs(result['holm'][k][0]-p)<1e-8,'tail')
    f=np.load(D/'extension.npz');tab=jsonread(D/'extension.json')
    for key,q in tab.items():
        t0=f['truth_'+key]
        for how,items in q.items():
            for meth,r in items.items():
                y=f[meth+'_'+how+'_'+key]
                need(abs((1-((y-t0)**2).sum()/(t0*t0).sum())-r['gain'][0])<1e-8,'forecast')
    ko=np.load(P/'p4585/grad2/local/kernel.npz');u=np.load(D/'modules.npz')
    data=list(csv.DictReader((D/'modules.csv').open()))
    counts={};maxerr=0
    for row in data:
        key=row['module'];method=row['method'];v=u[method+'_'+key]
        a=ko[key].astype(float)
        maxerr=max(maxerr,np.max(abs(a-a.transpose(0,2,1)))/np.max(abs(a)))
        a=(a+a.transpose(0,2,1))/2
        ids={'plain':[0],'neighbor':[0,6],'two':[0,6,2],'taught':[0,6,2,3,9]}[method]
        rhs=[float(x in [0,3])for x in ids];costs=[]
        for side in [0,1]:
            g=np.roll(a,(-6*side,-6*side),axis=(1,2))
            w=np.linalg.inv(g[:,ids][:,:,ids])@rhs
            y=np.einsum('ni,nij->nj',w,g[:,ids])
            need(np.allclose(y,v[:,side],atol=1.e-6),'projection')
            costs.append(np.sqrt((w@rhs)*g[:,0,0]))
        pass1=(v[:,:,1]>=.5)&(v[:,:,3]>=.25)&(np.max(abs(v[:,:,[2,6,9]]),-1)<=.1)
        extended=pass1&(v[:,:,4]>=.25)&(np.max(abs(v[:,:,[5,7,8,10,11]]),-1)<=.1)
        need(pass1.all(1).sum()==int(row['both']) and extended.all(1).sum()==int(row['extra']),'screen')
        equal=np.stack(costs,1)
        need(np.isclose(np.median(equal),float(row['cost'])),'cost')
        if method=='two'and pass1.all(1).any():
            hits=np.where(pass1.all(1))[0]
            counts[key]=dict(pair=hits.tolist(),cost=equal[hits].tolist(),normalizedSelf=(1/equal[hits]).tolist(),aliasRewrite=v[hits,:,4].tolist(),maxLeak=np.max(abs(v[hits][:,:,[5,7,8,10,11]]),-1).tolist())
    html=(D/'plant-color.html').read_text(encoding='utf8')
    import json
    lines=json.loads(html.split('const rows=')[1].split('function draw')[0].replace('-.','-0.').replace(',.',',0.'))
    case=pairs[60]
    need(case['id']=='CAPL4' and case['rare']==7 and case['major']==4,'case')
    for ij,(text,values) in enumerate(lines):
        j,k=divmod(ij,2)
        for l,m in enumerate([0,1,2,3,7,8,9,10]):
            rawscore=z[ii[case['e'],j,k],m]
            need(text[l]=='黑蓝棕灰绿橙粉紫红白黄'[rawscore.argmax()] and abs(values[l]-float(rawscore[7]-rawscore[4]))<=.0000501,'display')
    out=dict(phase=4588,local=True,official=False,updated=clock(),rows=len(ii),pairs=n,modules=len(data),asymmetry=float(maxerr),weakHits=counts)
    files=list(Path(__file__).parent.glob('p4588_*.py'))+[p for p in D.rglob('*') if p.is_file() and p.name!='final.json']
    out['files']={q.resolve().relative_to(ROOT).as_posix():sha(q) for q in sorted(files)}
    save(D/'final.json',out)
    print('ok',len(files),maxerr,counts)
if __name__=='__main__':audit()
