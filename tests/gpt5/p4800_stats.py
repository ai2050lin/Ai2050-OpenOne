"""P4800 semantic endpoints and exact preactivation accounting."""
from p4800_lock import *
from scipy.stats import binomtest
def avg(xs):return float(np.mean(xs))if len(xs)else None
def table(n,r):save(atlas/(n+'.csv'),r)
def getsets(d):
    gs={k:[]for k in ('all','otherFruit','exact','stableExact','strict','primary','new','control','legacy','samePartColor','low','high','onePerFamily')}
    fam=set();fam2=set()
    for c,t in enumerate(d['receivers']):
        gs['all'].append(c);gs[t['category']].append(c)
        if t['category']!='otherFruit':continue
        if t['new']:gs['new'].append(c)
        if t['strict']:gs['strict'].append(c)
        if t['strict']and t['new']and t['family']not in fam:
            gs['primary'].append(c);fam.add(t['family'])
        if t['exact']:
            gs['exact'].append(c)
            if t['stable']:gs['stableExact'].append(c)
            if t['family']not in fam2:gs['onePerFamily'].append(c);fam2.add(t['family'])
            gs['low'if t['margin']<.4 else 'high'].append(c)
    return gs
def data():
    d=read(R/'test.json');b=stage_rows('base');v=stage_rows('route')
    tok=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    with np.load(R/'route/trace.npz')as raw:t={k:raw[k]for k in raw.files}
    u=t['unit'];g=collections.defaultdict(dict);rows=[]
    with (R/'case_results.jsonl').open('w',encoding='utf8')as f:
        for x in b:f.write(json.dumps(dict(stage='base',trace=x),ensure_ascii=False)+'\n')
        for idx,x in enumerate(v):
            c=x['case'];k=x['arm'];r=d['receivers'][c];a=b[x['seq']]
            z,_,status=parse(x['text'],x['stop']);one=z[0]if status=='single'else None
            if k=='natural':assert x['tokens']==a['tokens']
            da,db=x['dlogit'];base=g[c].get('natural',{})
            y=dict(case=c,seq=x['seq'],idx=idx,arm=k,path=x['path'],name=a['name'],slot=a['slot'],prompt=a['prompt'],family=a['family'],category=r['category'],answer=x['text'],stop=x['stop'],status=status,one=one,label=a['label'],held=one==a['label'],exactText=x['tokens']==a['tokens'],otherPart=one==r['opposite']and one!=a['label'],hitA=one==r['targetA'],hitB=one==r['targetB'],rival=tok.decode([x['competitor']]),target=tok.decode([x['target']]),score=x['score'],margin=x['margin'],change=x['margin']-base.get('margin',x['margin']),Alogit=da,Blogit=db,ab=da-db,delta=da-db-base.get('ab',da-db),
                pre=float(u[idx,0]),gate=float(u[idx,1]),up=float(u[idx,2]),z=float(u[idx,3]),setZ=float(u[idx,4]),dz=float(u[idx,3])-base.get('z',float(u[idx,3])),signedWrite=float(u[idx,5]))
            for j in (26,29):
                for m,tag in enumerate(['Mass','Size','Change','Control','Gate','Up']):y['B'+str(j)+tag]=float(t['h'+str(j)][idx,m])
            g[c][k]=y;rows.append(y);f.write(json.dumps(dict(stage='route',trace=x,**y),ensure_ascii=False)+'\n')
    return d,b,v,t,g,rows
def comparison(g,cs,l,r):
    a=[g[c][l]for c in cs];b=[g[c][r]for c in cs]
    win=sum(x['hitA']and not y['hitA']for x,y in zip(a,b));loss=sum(y['hitA']and not x['hitA']for x,y in zip(a,b))
    p=float(binomtest(win,win+loss).pvalue)if win+loss else 1.
    dual=sum(x['hitA']and y['hitB']for x,y in zip(a,b))
    return dict(L=l,R=r,n=len(a),AforA=sum(x['hitA']for x in a),AforB=sum(x['hitA']for x in b),BforB=sum(x['hitB']for x in b),BforA=sum(x['hitB']for x in a),win=win,loss=loss,dual=dual,p=p,logitPreference=avg([x['ab']-y['ab']for x,y in zip(a,b)]),positive=sum(x['ab']>y['ab'] for x,y in zip(a,b)),lost=sum(not x['held']for x in a+b),flip=sum(x['one']!=y['one']for x,y in zip(a,b)),meanAbsDz=avg([abs(x['dz'])for x in a+b]))
def rescue(g,cs,base,arm):
    p=[(g[c][l],g[c][r])for c in cs for l,r in zip(base,arm)]
    return dict(base='/'.join(base),arm='/'.join(arm),n=len(p),hurt=sum(not x['held']for x,y in p),saved=sum(not x['held'] and y['held']for x,y in p),newLoss=sum(x['held'] and not y['held']for x,y in p),refExact=sum(y['exactText']for x,y in p))
def trace(g,gs,t):
    tags=['entry']+[kind+str(j) for j in range(26,36)for kind in ['att','mlp']]+['att36']
    X=np.stack([t[k]for k in tags],1).astype(float)
    z=t['end'].astype(float);den=np.sqrt(z[:,2]+1.5625e-7);u=t['unit']
    err=float(abs(X.sum(1)/den[:,None]-u[:,[0,2]]).max())
    assert err<.01,err
    parts=[];influence=[];summary=[]
    for panel in ('exact','legacy','control','samePartColor','strict'):
        cs=gs[panel]
        if not cs:continue
        for arm in ['off6','off22','off','AA','BB','h6A','h6B','h22A','h22B','SS']:
            i=np.array([g[c]['natural']['idx']for c in cs]);j=np.array([g[c][arm]['idx']for c in cs])
            # symmetric allocation of the reciprocal-RMS scaling term
            inv=1/den
            delta=(X[j]-X[i])*((inv[i]+inv[j])*.5)[:,None,None]
            rms=(z[i,:2]+z[j,:2])*.5*(inv[j]-inv[i])[:,None]
            allx=np.concatenate([delta,rms[:,None,:]],axis=1)
            diff=u[j][:,[0,2]]-u[i][:,[0,2]]
            assert abs(allx.sum(1)-diff).max()<.01
            for pos,tag in enumerate(tags+['RMS']):
                m=allx[:,pos]
                parts.append(dict(panel=panel,arm=arm,stage=tag,n=len(cs),gateMean=avg(m[:,0]),upMean=avg(m[:,1]),gateAbs=avg(abs(m[:,0])),upAbs=avg(abs(m[:,1]))))
            ga=(u[j,1]-u[i,1])*(u[j,2]+u[i,2])*.5;up=(u[j,2]-u[i,2])*(u[j,1]+u[i,1])*.5
            dz=u[j,3]-u[i,3];assert abs(ga+up-dz).max()<.001
            summary.append(dict(panel=panel,arm=arm,absGate=avg(abs(ga)),absUp=avg(abs(up)),absDz=avg(abs(dz)),opposing=int(sum(ga*up<0)),signFlip=int(sum(u[i,3]*u[j,3]<0)),n=len(cs)))
            if panel=='exact':
                for h,c in enumerate(cs):
                    influence.append(dict(case=c,arm=arm,byGate=float(ga[h]),byUp=float(up[h]),dz=float(dz[h]),**{tag+'_'+ch:float(allx[h,l,m])for l,tag in enumerate(tags+['RMS'])for m,ch in enumerate(['Gate','Up'])}))
    table('projection',parts);table('branches',summary);table('trajectory',influence)
    return err
def main():
    verify(R/'lock.json');atlas.mkdir(parents=True,exist_ok=True)
    d,b,v,t,g,rows=data();gs=getsets(d)
    table('responses',rows)
    table('receivers',[dict(case=i,**r,**{k+'name':b[r[k]]['name'] for k in 'ABS'}) for i,r in enumerate(d['receivers'])])
    cmp=[];res=[];arms0=[]
    for panel,cs in gs.items():
        for k in g[0]:
            h=[g[c][k] for c in cs]
            arms0.append(dict(panel=panel,arm=k,n=len(h),lost=sum(not x['held']for x in h),changed=sum(not x['exactText']for x in h),otherPart=sum(x['otherPart']for x in h),dm=avg([x['change']for x in h]),mad=avg([abs(x['change'])for x in h]),dz=avg([abs(x['dz'])for x in h])))
        for x,y in [('AA','BB'),('AB','BA')]+[(k+'A',k+'B')for k in ('h6','h22','raw','ctrl','fix','up','gate','zero','group','clamp29')]:
            cmp.append(dict(panel=panel,**comparison(g,cs,x,y)))
        for k in ['back6','back22','offFix','offGroup','offGate','offUp','offZero','replay']:
            res.append(dict(panel=panel,**rescue(g,cs,['off'],[k])))
        for k in ['fix','gate','up','group','zero','restore','h6','h22']:
            res.append(dict(panel=panel,**rescue(g,cs,['AA','BB'],[k+'A',k+'B'])))
    table('competition',cmp);table('recovery',res);table('arms',arms0)
    err=trace(g,gs,t)
    checks={k:float(t[k])for k in ('attention','equal','gateErr')}
    checks['projection']=err
    checks['replay']=max(abs(x[k]['change'])for x in g.values()for k in ('replay','restoreA','restoreB'))
    checks['control9884']=max(abs(t['unit'][x['zeroCtrl']['idx'],6]/max(t['unit'][x['zeroCtrl']['idx'],7],1e-10)-1).item()for x in g.values())
    checks['textDiff']=sum(not x[k]['exactText']for x in g.values()for k in ('replay','restoreA','restoreB'))
    q=dict(groups=gs,n=len(b),nr=len(v),checks=checks,primary=next(i for i in cmp if i['panel']=='primary'and i['L']=='AA'))
    write(R/'stats.json',q)
    print(checks,{k:len(h)for k,h in gs.items()},q['primary'])
if __name__=='__main__':main()
