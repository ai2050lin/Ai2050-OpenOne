"""P4560 raw trajectory and output recovery to F relative to E, paired arm advantages."""
from p4560_measure import *
COMP=dict(jointVsSelf=(5,2),jointVsWrong=(5,6),otherFocus=(5,7),aliasAdv=(3,4),
          writeVsMean=(14,9),writeVsWrong=(14,15),earlyVsEmb=(11,10),twoVsOwn=(13,12))
def run(d,store):
    dat=field('late');k=field('kernel');a,_,_=bank();labels=read(D/'late/offline_plan.json')['design']['arms']
    labels[8]='Ereplay'
    res=evaluate(dat['score'],labels,COMP);rows=[]
    err=dat['errors'].astype(float).sum(0).reshape(334,4,14,3).sum(1)
    for label,idx in [('controls',k['ok']),('perfect',k['ok']&k['good']),('bothKnown',k['ok']&k['good']&k['good'][k['wrong']])]:
        for meta,i,agg in records(a,idx):
            for j,name in enumerate(labels[1:8]+labels[9:]):
                amt,x,y=err[i,j].T
                rows.append(add(dict(**meta,sample=label,arm=name),agg,dict(power=amt),dict(G=(y-x,y),ratio=(amt,y))))
    res['internal']=rows;report(d,store,res)
if __name__=='__main__':
    calc(protocol('transfer',dict(SPEC,measure='late protocol. Second E replay renamed. As measure, F/E baseline color groups. Internal post-O SSE before propagation separate, normalized by F-E. Only controls/bothKnown owner rows and contrasts have deranged wrong donors. E/F errors study and prior exposed cases not knowledge evidence.'),['measure','transfer'],['late','kernel']),run)
