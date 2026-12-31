from p4802_lock import *
from scipy.stats import binomtest
def table(k,items):save(atlas/(k+'.csv'),items)
def mean(a):
    a=list(a)
    return float(np.mean(a))if len(a)else None
def section(d,b):
    co={r['seq']:i for i,r in enumerate(d['receivers'])}
    groups=collections.defaultdict(list)
    for i,c in co.items():
        x=b[i];groups['all'].append(c);groups[x['kind']].append(c)
        if x['kind']=='color':
            groups[x['cat']].append(c)
            groups['newColor'if x['source']=='new'else 'reuse'].append(c)
            if x['source']=='new':groups[x['word']+'_color'].append(c)
    for k in ('pairs','primary'):
        for n,v in enumerate(('Color','Name')):groups[k+v]=[co[p[n]]for p in d[k]]
    names={b[i]['name']:c for i,c in co.items()if b[i]['kind']=='category'}
    for i,c in co.items():
        if b[i]['kind']=='color'and b[i]['name'] in names:
            groups['dualColor'].append(c);groups['dualCategory'].append(names[b[i]['name']])
    return dict(groups)
def trace(d,b,gs):
    f=np.load(R/'base/trace.npz');a=np.load(R/'base/native.npz')
    units=d['units'];eps=read(MODELS['glm']/'config.json')['rms_norm_eps']
    ids=np.array([r['seq']for r in d['receivers']])
    aU=a['up'][:,units]
    den=np.sqrt(f['rms2'][:,None]+eps)
    raw=f['embed'].copy();by=[];pieces=[];names=[];route=[];traj=[]
    def collect(k,x):
        pieces.append(x[ids]/den[ids]);names.append(k)
    collect('embed',raw)
    for j in range(37):
        for t in ['att','mlp']:
            if j==36 and t=='mlp':continue
            k=t+str(j);raw+=f[k];collect(k,f[k])
        if j in (3,7,13,19,25,28,31,33,34,35,36):
            for group in ('newColor','name','category','pairsColor','pairsName'):
                ii=ids[gs[group]]
                for h,key in enumerate(units):
                    traj.append(dict(panel=group,stage=j+1 if j<36 else '36postAtt',unit=key,G=mean(raw[ii,h]/den[ii,0]),U=mean(raw[ii,11+h]/den[ii,0]),signU=mean(raw[ii,11+h]*aU[ii,h]>0)))
    x=raw/den;ga=x[:,:11]/(1+np.exp(-x[:,:11]));uu=x[:,11:]
    err=[float(abs(y-a[k][:,units]).max())for k,y in [('up',uu),('gate',ga),('z',ga*uu)]]
    print('source error',err)
    assert max(err)<.01
    for group in ('reuse','newColor','name','category','pairsColor','pairsName'):
        for h,key in enumerate(units):
            for name,z in zip(names,pieces):
                ii=gs[group];by.append(dict(panel=group,unit=key,module=name,gate=mean(z[ii,h]),up=mean(z[ii,h+11]),gate_sd=float(z[ii,h].std()),up_sd=float(z[ii,h+11].std())))
    table('sources',by);table('trajectory',traj)
    return err
def run():
    atlas.mkdir(exist_ok=True)
    d=read(R/'test.json');b=out('base');gs=section(d,b)
    err=trace(d,b,gs)
    print({k:len(gs[k])for k in gs})
    if 'trace'in sys.argv:return
    v=out('trial');tr=np.load(R/'trial/trace.npz');unit=tr['unit']
    sel=d['receivers'];u=d['units'];rows=[];zrows=[];pairs=[];pan=[];sums=[];neuro=[];flow=[]
    g=collections.defaultdict(dict);prior=np.array(d['direct'])
    def score(x):
        a=np.array(x['colors55']).reshape(11,5)
        return a.mean(1)
    with (R/'case_results.jsonl').open('w',encoding='utf8')as f:
        for x in b:
            f.write(json.dumps(dict(stage='base',held=correct(x,x['label']),trace=x),ensure_ascii=False)+'\n')
        for j,x in enumerate(v):
            i=x['seq'];k=x['arm'];c=x['case'];a=b[i];r=sel[c]
            if k=='natural':ref=x
            m=margin(a);dd=score(x)-score(ref);dd=(dd-dd.mean())*1.1
            ix=colors.index(a['word']) if a['kind']!='category'else None
            base=dict(case=c,seq=i,arm=k,kind=a['kind'],cat=a['cat'],name=a['name'],label=a['label'])
            y=dict(**base,idx=j,source=a['source'],prompt=a['prompt'],original=a['text'],answer=x['text'],held=correct(x,a['label']),first=x['target']==x['tokens'][0],identical=a['tokens']==x['tokens'],gap=x['margin'],change=x['margin']-ref['margin'],color=dd[ix]if ix!=None else None,donor=r.get(k),**dict(zip(colors,dd.tolist())))
            g[c][k]=y;rows.append(y)
            if k in ('natural','att','mlp','both','rescueU','rescueG','rescueZ'):
                for h,id in enumerate(u):
                    val=unit[j,:,h]
                    zrows.append(dict(**base,unit=id,pre=val[0],gate=val[1],up=val[2],z=val[3],post=val[4]))
            f.write(json.dumps(dict(stage='trial',trace=x,**y),ensure_ascii=False)+'\n')
    table('answers',rows);table('activation',zrows)
    dis={}
    for group,ii in gs.items():
        if not ii:continue
        def rem(i,k):return not g[i][k]['held']
        def feature(k):return unit[[g[i][k]['idx']for i in ii],:,:11].astype(float)
        for k in dict.fromkeys(x['arm']for x in v):
            sub=[i for i in ii if k in g[i]]
            if not sub:continue
            ref='both' if k.startswith('rescue')else 'att'if k=='attZ'else 'mlp'if k=='mlpZ'else 'all'
            a=[g[i][k]for i in sub]
            pan.append(dict(panel=group,arm=k,N=len(a),lost=sum(rem(i,k)for i in sub),firstLost=sum(not x['first']for x in a),same=sum(x['identical']for x in a),margin=mean(x['change']for x in a),meanAbs=mean(abs(x['change'])for x in a),color=mean(x['color']for x in a if x['color']!=None),base=ref,damaged=sum(rem(i,ref)for i in sub),saved=sum(rem(i,ref)and not rem(i,k)for i in sub),harm=sum(not rem(i,ref)and rem(i,k)for i in sub)))
        dis[group]={}
        for key,ks in [('cross',['same','cross','wrong','otherForm']),('form',['same','otherForm','wrong']),('shared',['same','wrong']),('lex',['cross','wrong'])]:
            sub=[i for i in ii if all(k in g[i]for k in ks)]
            dis[group][key]=dict(n=len(sub),lost=sum(rem(i,'all')for i in sub),**{k:[sum(rem(i,'all')and not rem(i,k)for i in sub),sum(not rem(i,'all')and rem(i,k)for i in sub),mean(g[i][k]['change']for i in sub)]for k in ks})
        orig=feature('natural')
        for h,id in enumerate(u):
            w=orig[:,:,h]
            if h<3:
                a=[g[i]['n'+str(id)]for i in ii];ctrl=[g[i]['ctrl'+str(id)]for i in ii]
                x=np.array([[r[k]for k in colors]for r in a]);p=-prior[:,h]
                xctrl=np.array([[r[k]for k in colors]for r in ctrl])
                neuro.append(dict(panel=group,unit=id,n=len(a),agree=int((x*p>0).sum()),ctrlAgree=int((xctrl*p>0).sum()),r=float(np.corrcoef(x.mean(0),p)[0,1]),avgNorm=mean(np.linalg.norm(x,axis=1)),controlNorm=mean(np.linalg.norm(xctrl,axis=1)),posZ=int((w[:,3]>0).sum()),avgZ=mean(w[:,3]),**dict(zip(colors,x.mean(0).tolist()))))
            for k in ['att','mlp','both']:
                q=feature(k)[:,:,h];dg=q[:,1]-w[:,1];du=q[:,2]-w[:,2]
                c1=dg*w[:,2];c2=du*w[:,1];co=dg*du
                assert abs(c1+c2+co-(q[:,3]-w[:,3])).max()<.01
                flow.append(dict(panel=group,unit=id,arm=k,n=len(ii),meanZ=mean(w[:,3]),dg=mean(abs(c1)),du=mean(abs(c2)),interaction=mean(abs(co)),absDz=mean(abs(q[:,3]-w[:,3])),deltaZ=mean(q[:,3]-w[:,3]),flipUp=int((q[:,2]*w[:,2]<0).sum()),flipG=int((q[:,1]*w[:,1]<0).sum())))
    for kind in ['primary','pairs','dual']:
        ca,cb=gs[kind+'Color'],gs[kind+('Name'if kind!='dual'else 'Category')]
        for k in ('n9562','ctrl9562','n12412','ctrl12412','n1409','ctrl1409','trio','ctrlT','shared','ctrlC','all','ctrlAll','att','mlp','both','rescueZ'):
            items=[]
            for i,j in zip(ca,cb):
                a=g[i][k];x=g[j][k]
                item=dict(panel=kind,arm=k,i=i,j=j,object=a['name'],color=a['label'],fact=x['label'],lossA=not a['held'],lossB=not x['held'],marginA=a['change'],marginB=x['change'],distributionA=a['color'],distributionB=x['color'])
                pairs.append(item);items.append(item)
            na=sum(x['lossA']and not x['lossB']for x in items);nb=sum(x['lossB']and not x['lossA']for x in items)
            sums.append(dict(panel=kind,arm=k,n=len(items),colorOnly=na,otherOnly=nb,effect=(na-nb)/len(items),p=binomtest(na,na+nb,.5).pvalue if na+nb else 1.,colorMean=mean(x['marginA']for x in items),otherMean=mean(x['marginB']for x in items)))
    for kind in ['primary','pairs','dual']:
        v=sorted([x for x in sums if x['panel']==kind and x['arm'].startswith('n')],key=lambda a:a['p'])
        last=0.
        for k,row in enumerate(v):row['holm']=last=max(last,min(1.,row['p']*(3-k)))
    for key,vals in [('panels',pan),('pairRows',pairs),('pairTests',sums),('effects',neuro),('calls',flow)]:table(key,vals)
    write(R/'stats.json',dict(groups=gs,sourceError=err,donors=dis,paired=sums))
if __name__=='__main__':run()
