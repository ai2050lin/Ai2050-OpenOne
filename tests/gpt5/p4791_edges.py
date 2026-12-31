"""Read back holdout signed writes and compare removal with matched-energy controls."""
from p4791_stats import *
def effects():
    base=byitem(R);dat=byitem(U);voc=read(R/'vocab.json');ns=read(R/'natural.json')
    tr=np.load(U/'glm/trace.npz');fit=np.load(R/'discovery/glm/native.npz')
    groups=read(R/'groups.json');upper=[];vs=[];link=[];audit=[];events=[]
    for f in range(4):
        pool=pick(dat,f);a=[x['raw'] for x in pool];ii=[x['item'] for x in a];fl=np.array([x['group']=='flower'for x in a])
        for x in pool:
            if changed(x['raw'],x['GU']) or changed(x['raw'],x['swap']):
                events.append(dict(item=x['raw']['item'],prompt=x['raw']['prompt'],z=x['raw']['z'],joint=x['GU']['z'],**{k:y['answer']for k,y in x.items()}))
        for j in range(29,36):
            h=groups[str(j)];idx=h['G']+h['U']+h['C']
            coef=tr[f'group{j}'][::5,:8][ii].astype(float)/tr['rms'][::5][ii]
            g=(coef[fl].mean(0)-coef[~fl].mean(0))*fit[f'proj{j}'][0,idx]
            u=np.array([x['up']for x in a])[fl];u-=u.mean()
            cov=(u@coef[fl])*fit[f'proj{j}'][1,idx]/(u@u)
            for k,n in enumerate(idx):
                link.append(dict(form=f,layer=j,unit=n,role='GGUUCCCC'[k],oldGate=h['gateScore'][k],oldUp=h['upScore'][k],testGate=g[k],testUp=cov[k]))
        for scope in ['all','flower','rest']:
            part=[x for x in pool if scope=='all'or (x['raw']['group']=='flower')==(scope=='flower')]
            diff=lambda arm,m:np.array([x['raw'][m]-x[arm][m]for x in part])
            item=dict(f=f,scope=scope,n=len(part),excess=ci(abs(diff('GU','z'))-abs(diff('match','z'))))
            for arm in ('G','U','GU','match','rescue','swap'):
                item[arm]=dict(mean=[float(diff(arm,k).mean())for k in ('rawGate','gate','up','actualZ')],abs=[float(abs(diff(arm,k)).mean())for k in ('rawGate','gate','up','actualZ')],
                      flip=sum(changed(x['raw'],x[arm])for x in part),damage=sum(damage(x['raw'],x[arm])for x in part),complete=sum(complete(x[arm])for x in part),
                      text=sum(complete(x['raw'])and complete(x[arm])and x['raw']['answer']!=x[arm]['answer']for x in part))
            damaged=[x for x in part if damage(x['raw'],x['GU'])]
            item.update(restore=sum(recovered(x['raw'],x['rescue'])for x in damaged),mimic=sum(recovered(x['GU'],x['swap'])for x in damaged),
              matchSame=sum(recovered(x['GU'],x['match'])for x in damaged),both=sum(recovered(x['raw'],x['rescue'])and recovered(x['GU'],x['swap'])for x in damaged))
            upper.append(item)
            print(f,scope,np.round(item['excess'],3),'GU,control',np.round([item[b]['abs'][-1]for b in ('GU','match')],3),'d r m',len(damaged),item['restore'],item['mimic'])
        v=[voc[i]for i in ii];assert all(x['item']==k for k,x in zip(ii,v))
        vrow=dict(f=f,n=len(v),flip=sum(x['actual']!=x['off']for x in v),predicted=sum(x['pred']!=x['actual']for x in v),wrong=sum(x['pred']!=x['off']for x in v),
          hit=sum(x['actual']!=x['off']==x['pred']for x in v),falseAlarm=sum(x['actual']==x['off']!=x['pred']for x in v),
          sign=sum(x['topEffect']*x['staticEffect']>0 for x in v),
          flowerSign=sum((base[i]['raw']['gap']-base[i]['off']['gap'])*base[i]['raw']['z']>0 for i in ii))
        for k in ['cos','pulseCos','ctrlCos','wrongCos','wrongPulse','kl','actualNorm','predictedNorm']:
            vrow[k]=float(np.median([x[k]for x in v]))
        vs.append(vrow);print(vrow)
        for i in ii:
            x=base[i];u=dat[i];r=x['raw']
            audit.append(dict(item=i,name=r['name'],form=f,group=r['group'],position=r['position'],top=r['top'],runner=r['runner'],gate=r['gate'],up=r['up'],z=r['z'],lead=r['lead'],cos=voc[i]['cos'],flowerPlant=r['gap']-x['off']['gap'],margin=voc[i]['topEffect'],**{k:t['actualZ']for k,t in u.items()}))
    save(atlas/'upstream.csv',link);save(atlas/'native.csv',audit);save(U/'events.csv',events)
    write(U/'conclusion.json',upper);write(R/'vocab_stats.json',vs)
if __name__=='__main__':effects()
