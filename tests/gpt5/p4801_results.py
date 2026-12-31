from p4801_stats import *
def detail():
    d=read(R/'test.json');b=outputs('base')
    groups=sets(d);stat={};a=collections.defaultdict(dict);entries=[];panels=[];matrix=[]
    for tag in ('route','fixed'):
        for j,x in enumerate(outputs(tag)):
            c=x['case'];k=x['arm'];r=d['receivers'][c];y=r['top']
            if k=='natural':
                sc=np.array(x['colors55']).reshape(11,5);fixed=sc.argmax(1);nat=sc.max(1);rank=1+(-nat).argsort().argsort()
            if tag=='route'and k not in ('dropAll','zero','restoreC','dropC'):continue
            z,_,status=parse(x['text'],x['stop']);one=z[0]if status=='single'else None
            cur=np.array(x['colors55']).reshape(11,5)[np.arange(11),fixed];delta=cur-nat
            contrast=(delta-delta.mean())*1.1
            val=dict(case=c,arm=k,one=one,held=one==r['winner'],rank=int(rank[colors.index(one)])if one in colors else None,answer=x['text'],seq=x['seq'],prompt=b[x['seq']]['prompt'],original=r['winner'],panel=c in groups['exact'],**dict(zip(colors,contrast.tolist())))
            if k[0]in ('P','I'):
                m=int(k[1:]);sign=-1 if k[0]=='P'else 1
                val.update(mode=k[0],color=colors[m],priorRank=int(rank[m]),signed=sign*contrast[m],strongest=bool((contrast*sign).argmax()==m),targetWin=one==colors[m])
            a[c][k]=val
            if tag=='fixed':entries.append(dict(stage=tag,trace=x,**val))
    table('fixed',[{k:v for k,v in x.items()if k!='trace'}for x in entries])
    with (R/'case_results.jsonl').open('a',encoding='utf8')as f:
        for x in entries:f.write(json.dumps(x,ensure_ascii=False)+'\n')
    for key in ('exact','family','new','all','control','legacy'):
        ii=groups[key];p={};stat[key]=p
        for k in ['dropAll','remove24','zero','shared7','only9884','only7','restoreC','dropC','replayAll']:
            p[k]=[sum(a[i][k]['held']for i in ii),sum(not a[i]['dropAll']['held']and a[i][k]['held']for i in ii),sum(a[i]['dropAll']['held']and not a[i][k]['held']for i in ii)]
        for arm in 'PI':
            for m in range(11):
                xx=[a[i][arm+str(m)] for i in ii];who=d['dictionary']['pos'if arm=='P'else'neg'][m][:8]
                matrix.append(dict(panel=key,group=arm,source=colors[m],ids=' '.join(map(str,who)),n=len(xx),**{col:avg(x[col]for x in xx)for col in colors}))
            for rk in (1,2,3,0):
                xx=[a[i][arm+str(m)]for i in ii for m in range(11)if rk==0 or min(3,a[i][arm+str(m)]['priorRank'])==rk]
                s=dict(n=len(xx),effect=avg(x['signed']for x in xx),expected=sum(x['signed']>0 for x in xx),strongest=sum(x['strongest'] for x in xx),lost=sum(not x['held']for x in xx),target=sum(x['targetWin']for x in xx))
                s['expected']=int(s['expected'])
                panels.append(dict(panel=key,group=arm,rank=rk,**s));p[arm+str(rk)]=s
    table('specific',panels);table('matrix',matrix);write(R/'specificStats.json',stat);print(stat['exact'])
if __name__=='__main__':
    run();detail()
