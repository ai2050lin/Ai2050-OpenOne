from p4803_lock import *
from scipy.special import expit
from scipy.stats import binomtest
def groups(d,b):
    gs=collections.defaultdict(list)
    for i,r in enumerate(d['receivers']):
        x=b[r['seq']];k=x['kind'];origin=x['origin']
        gs[k].append(i)
        if k!='color':continue
        for q in (origin,'cat_'+x['cat'],'form_'+str(x['form']),'label_'+x['label'],'len_'+str(len(d['seq'][r['seq']]))):gs[q].append(i)
        if origin!='seen':gs['unseen'].append(i)
        if origin=='added'and r['full']:gs['primary'].append(i)
        if r['zhPeer']>=0:gs['dual'].append(i)
        if r['attr']>=0:gs['attr'].append(i)
        if r['cross']>=0:gs['cross'].append(i)
    return dict(gs)
def geometry(d,b,gs):
    atlas.mkdir(parents=True,exist_ok=True)
    ids=d['units']+d['controls']
    ref=np.load(prev82/'base/native.npz')['z'][d['discovery']][:,ids].astype(float)
    z=np.load(R/'base/native.npz')['z'][:,ids].astype(float)
    std=ref.std(0);A=(z-ref.mean(0))/std
    f=np.load(R/'base/trace.npz')
    raw=f['embed'].astype(float)
    spans=[('embed',raw.copy())]
    for i in range(37):
        for ty in (['att','mlp']if i<36 else ['att']):
            h=f[ty+str(i)];raw+=h;spans.append((ty+str(i),h))
    q,u=np.split(raw/np.sqrt(f['rms2']+read(MODELS['glm']/'config.json')['rms_norm_eps'])[:,None],2,axis=1)
    natural=np.load(R/'base/native.npz')
    err=[float(abs(t-natural[k][:,d['units']]).max())for k,t in zip(['gate','up','z'],[q*expit(q),u,q*expit(q)*u])]
    assert max(err)<.01,err
    rows=[];pairs=[]
    for c,r in enumerate(d['receivers']):
        for arm in 'fact peer false same wrong cross attr zh zhPeer zhWrong'.split():
            h=r[arm];i=r['seq']
            if h<0:continue
            row=dict(case=c,arm=arm,seq=i,donor=h,name=b[i]['name'],other=b[h]['name'],kind=b[i]['kind'],origin=b[i]['origin'],sameID=int(b[h]['tokens'][0]==b[i]['tokens'][0]),lengthDiff=len(d['seq'][h])-len(d['seq'][i]))
            for k,tag in enumerate(['V','I','F','ctrlV','ctrlI','ctrlF']):
                t=slice(32*k,32*k+32)
                row[tag]=float(np.sqrt(np.mean((A[i,t]-A[h,t])**2)))
            pairs.append(row)
    save(atlas/'distances.csv',pairs)
    for j,m in enumerate(d['units']):
        k=['value','within','template'][j//32]
        rows.append(dict(unit=m,group=k,score=d['score'][k][j],control=d['controls'][j],std=std[j],ctrlStd=std[j+96],**{axis+'Source':max(spans,key=lambda t:t[1][:,j+s].std())[0]for axis,s in [('gate',0),('up',96)]}))
    save(atlas/'members.csv',rows)
    tab=[]
    for group,cs in gs.items():
        for a,alt in [('fact','peer'),('fact','false'),('fact','attr'),('fact','cross'),('zh','zhPeer'),('zh','zhWrong'),('peer','false'),('same','wrong')]:
            rs=[d['receivers'][i]for i in cs if min(d['receivers'][i][a],d['receivers'][i][alt])>=0]
            if not rs:continue
            i,t,h=[np.array([r[j]for r in rs])for j in ['seq',a,alt]]
            for j,k in enumerate(['V','I','F','ctrlV','ctrlI','ctrlF']):
                x=A[:,32*j:32*j+32]
                dist=lambda p:np.sqrt(((x[i]-x[p])**2).mean(1))
                v,w=dist(t),dist(h)
                tab.append(dict(panel=group,test=a+'-'+alt,bank=k,n=len(rs),closer=int((v<w).sum()),left=v.mean(),right=w.mean(),delta=(w-v).mean()))
    save(atlas/'relations.csv',tab)
    hist=[]
    for key in [k for k in f.files if re.fullmatch('h[0-9]+',k)]:
        for part,x in zip(['span','last'],f[key].astype(float)):
            for grp in ['primary','unseen','color']:
                for a,alt in [('fact','peer'),('zh','zhPeer'),('fact','attr'),('fact','cross')]:
                    rs=[d['receivers'][i]for i in gs[grp] if min(d['receivers'][i][a],d['receivers'][i][alt])>=0]
                    if not rs:continue
                    i,t,h=[np.array([r[j]for r in rs])for j in ['seq',a,alt]]
                    v,w=[np.linalg.norm(x[i]-x[p],axis=1)for p in (t,h)]
                    hist.append(dict(layer=key,part=part,panel=grp,test=a+'-'+alt,n=len(i),closer=int((v<w).sum()),ties=int((v==w).sum()),left=v.mean(),right=w.mean()))
    save(atlas/'stages.csv',hist)
    return err
def score(x,b,j):
    a=b[x['seq']]
    words=re.findall('[a-z]+',x['text'].lower())
    hues=set(words)&set(colors)
    return dict(idx=j,case=x['case'],seq=x['seq'],name=a['name'],kind=a['kind'],origin=a['origin'],arm=x['arm'],prompt=a['prompt'],label=a['label'],answer=x['text'],stop=x['stop'],held=held(x,a),first=x['tokens'][0]==a['tokens'][0],change=x['tokens']!=a['tokens'],margin=x['margin'],shift=x['margin']-margin(a),other=a['kind']=='color'and bool(hues)and a['label']not in hues,mention=a['label'].lower()in words)
def paired(a,b):
    up=sum(int(x and not y)for x,y in zip(a,b));dn=sum(int(y and not x)for x,y in zip(a,b))
    return dict(n=len(a),left=sum(a),right=sum(b),plus=up,minus=dn,p=binomtest(up,up+dn).pvalue if up+dn else 1.)
def analyze():
    d=read(R/'test.json');b=data('base');gs=groups(d,b);err=geometry(d,b,gs)
    print('geometry',err)
    if 'base'in sys.argv:return
    v=data('trial');rows=[score(x,b,j)for j,x in enumerate(v)];save(atlas/'answers.csv',rows)
    with (R/'case_results.jsonl').open('w',encoding='utf8')as file:
        for x in b:print(json.dumps(dict(stage='base',trace=x,held=held(x,x)),ensure_ascii=False),file=file)
        for x,t in zip(v,rows):print(json.dumps(dict(stage='trial',trace=x,**t),ensure_ascii=False),file=file)
    idx=collections.defaultdict(dict)
    for x in rows:idx[x['case']][x['arm']]=x
    u=np.load(R/'trial/trace.npz')['unit'].astype(float)
    summary=[];contrast=[];upstream=[]
    for grp,cs in gs.items():
        for arm in sorted({x['arm']for x in rows}):
            ix=[idx[c]for c in cs if arm in idx[c]]
            if not ix:continue
            z=[t[arm]for t in ix]
            ag=arm.startswith('joint')or arm.startswith('rescue')
            bg='both'if ag else arm[:-1]if arm in ['attZ','mlpZ']else 'core'
            summary.append(dict(panel=grp,arm=arm,n=len(z),loss=sum(not x['held']for x in z),flip=sum(not x['first']for x in z),change=sum(x['change']for x in z),other=sum(x['other']for x in z),mention=sum(x['mention']for x in z),limit=sum(x['stop']=='limit'for x in z),shift=np.mean([x['shift']for x in z]),ref=bg,damaged=sum(not t[bg]['held']for t in ix),**{'saved':sum(t[arm]['held']and not t[bg]['held']for t in ix),'new':sum(not t[arm]['held']and t[bg]['held']for t in ix)}))
        for a,alt in [('fact','peer'),('fact','false'),('fact','attr'),('fact','cross'),('zh','zhPeer'),('zh','zhWrong'),('same','wrong'),('jointFact','jointPeer'),('jointFact','jointFalse'),('rescueG','rescueU'),('core','ctrlCore'),('value','ctrlV'),('within','ctrlI'),('template','ctrlF')]:
            for subset in ('all','damaged'):
                ref='both'if a.startswith(('joint','rescue'))else 'core'
                ii=[idx[c]for c in cs if a in idx[c]and alt in idx[c]and(subset=='all'or not idx[c][ref]['held'])]
                contrast.append(dict(panel=grp,test=a+'-'+alt,sample=subset,**paired(*[[r[k]['held']for r in ii]for k in [a,alt]])))
        for arm in ['att','mlp','both']:
            (g,p,z),(g2,p2,z2)=[u[[idx[c][k]['idx']for c in cs],1:4,:96].transpose(1,0,2)for k in ['natural',arm]]
            parts=[(g2-g)*p,g*(p2-p),(p2-p)*(g2-g),z2-z]
            assert abs(sum(parts[:3])-parts[3]).max()<.01
            for j,k in enumerate('VIF'):
                amounts=[np.linalg.norm(h[:,j*32:j*32+32],axis=1).mean()for h in parts]
                upstream.append(dict(panel=grp,arm=arm,bank=k,gate=amounts[0],up=amounts[1],interaction=amounts[2],total=amounts[3]))
    for k,tab in [('panels',summary),('paired',contrast),('sources',upstream)]:save(atlas/(k+'.csv'),tab)
    write(R/'stats.json',dict(groups=gs,sourceError=err,n=len(b),valid=len(d['eligible']),receivers=len(idx),trial=len(v),baseHeld=sum(held(x,x)for x in b)))
if __name__=='__main__':analyze()
