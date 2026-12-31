from p4802_stats import *
def main():
    d=read(R/'test.json');b=out('base');gs=section(d,b);v=out('dose');u=np.load(R/'dose/trace.npz')['unit'];tr=out('trial')
    a=collections.defaultdict(dict);t=collections.defaultdict(dict)
    for j,x in enumerate(v):a[x['case']][x['arm']]=j
    for x in tr:t[x['case']][x['arm']]=x
    def score(x):
        z=np.array(x['colors55']).reshape(11,5).mean(1)
        return (z-z.mean())*1.1
    cos=lambda x,y:float(x@y/max(1e-14,np.linalg.norm(x)*np.linalg.norm(y)))
    detail=[];changes=[];summary=[]
    for c,k in a.items():
        j=k['natural'];w=b[v[j]['seq']]
        for h,id in enumerate(d['units'][:3]):
            p=v[k['plus'+str(id)]];m=v[k['minus'+str(id)]]
            changes.append(dict(case=c,seq=w['seq'],kind=w['kind'],unit=id,expected=w['label'],answerPlus=p['text'],answerMinus=m['text'],lostPlus=not correct(p,w['label']),lostMinus=not correct(m,w['label']),**dict(zip(colors,((score(p)-score(m))/2).tolist()))))
    for c,r in zip(gs['primaryColor'],gs['primaryName']):
        for h,id in enumerate(d['units'][:3]):
            def one(i):
                val=u[a[i]['natural'],:,h];ab=score(t[i]['n'+str(id)])-score(t[i]['natural'])
                signed=score(v[a[i]['plus'+str(id)]])-score(v[a[i]['minus'+str(id)]])
                return val,ab,signed
            x,y,z=one(c);m,n,o=one(r)
            detail.append(dict(colorCase=c,nameCase=r,unit=id,gateA=x[1],gateB=m[1],upA=x[2],upB=m[2],zA=x[3],zB=m[3],flipZ=bool(x[3]*m[3]<0),flipG=bool(x[1]*m[1]<0),flipU=bool(x[2]*m[2]<0),naturalCos=cos(y,n),fixedCos=cos(z,o),normA=np.linalg.norm(z)/2,normB=np.linalg.norm(o)/2,alignA=cos(y,-x[3]*z),alignB=cos(n,-m[3]*o)))
    for id in d['units'][:3]:
        r=[v0 for v0 in detail if v0['unit']==id];lost=[x for x in changes if x['unit']==id]
        summary.append(dict(unit=id,n=len(r),flipZ=sum(x['flipZ']for x in r),flipG=sum(x['flipG']for x in r),flipU=sum(x['flipU']for x in r),abPos=sum(x['naturalCos']>0 for x in r),signedPos=sum(x['fixedCos']>0 for x in r),medianA=float(np.median([x['naturalCos']for x in r])),medianS=float(np.median([x['fixedCos']for x in r])),align=sum(int(x[k]>0)for x in r for k in ('alignA','alignB')),lost=sum(x['lostPlus']+x['lostMinus']for x in lost)))
    table('signedPairs',detail);table('signedEffects',changes)
    write(R/'signedStats.json',summary);print(summary)
    file=R/'case_results.jsonl'
    with file.open(encoding='utf8')as f:assert sum(1 for x in f)==len(b)+len(tr)
    with file.open('a',encoding='utf8')as f:
        for x in v:f.write(json.dumps(dict(stage='signed',trace=x,held=correct(x,b[x['seq']]['label'])),ensure_ascii=False)+'\n')
if __name__=='__main__':main()
