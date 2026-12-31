"""Post-run review of changed sentences, token overlaps, and four-way histories."""
from p4793_stats import *
def main():
    spec=read(R/'test.json');s=spec['cases'];b=read(R/'base/outputs.json');t=read(R/'test/outputs.json');rr=read(R/'analysis.json')
    assert not rr['replayFailed']
    G={i:{x['arm']:x for x in t if x['seq']==i}for i in spec['receivers']}
    notes={47:'单复数',48:'冠词及单复数',54:'内尺寸替代多种尺寸，范围收窄',61:'仅联合越界，补冠词',144:'补冠词，仍为电流',145:'补冠词，仍为电流',212:'补液体体积',217:'稀释应用，测量信息不再明确',270:'牛排退到肉类，细节损失',428:'乘客替代人',557:'整理替代存放',563:'仅存放，衣物信息丢失',580:'增加重要，省 files',587:'增加重要'}
    branches=[];review=[];snap=[]
    for i,g in G.items():
        r=b[i];q=s[str(i)];j=r['at']
        for key in ('A','D','AD'):
            if g[key]['text']==r['text']:continue
            rec=dict(seq=i,name=r['name'],primary=q['primary'],arm=key,natural=r['text'],removed=g[key]['text'],review=notes[i],
                sameName=b[q['s']]['name'],sameNatural=b[q['s']]['text'],sameRecovery=g['same'+key]['text'],
                otherName=b[q['o']]['name'],otherNatural=b[q['o']]['text'],otherRecovery=g['other'+key]['text'])
            review.append(rec)
        r0=dict(seq=i,name=r['name'],primary=q['primary'],at=j)
        for k in ['natural','A','D','AD']:
            u=g[k]['applied'][1];r0[k]=u['margin']
        r0['prefixFixed']=all(g[k]['applied'][1]['matchedHistory']for k in ['natural','A','D','AD'])
        r0['ADsameD']=g['D']['text']==g['AD']['text']
        r0['targetShared']=r['tokens'][j]==b[q['s']]['tokens'][b[q['s']]['at']]
        r0['exactTargetInName']=r['tokens'][j]in readpanel[i]
        branches.append(r0)
        if i in [48,61,144,145,212,217,270,563]:
            for k,y in g.items():
                for a in y['applied']:
                    snap.append(dict(seq=i,prompt=y['prompt'],arm=k,**a,compScore=a['score']-a['margin'],text=y['text']))
    save(atlas/'review.csv',review);save(atlas/'four.csv',branches);save(atlas/'examples.csv',snap)
    def stats(ix):
        out=dict(n=len(ix),identical=sum(x['ADsameD']for x in ix),fixed=sum(x['prefixFixed']for x in ix),sameWord=sum(x['targetShared']for x in ix))
        for site in ('A','D'):
            cells=[r['seq']for r in ix];l=0 if site=='A'else 1
            def flip(k,i):return gval(k,i)<0
            def gval(k,i):return G[i][k]['applied'][l]['margin']
            for alt in ['control','wrong']:
                k=alt+site
                out[site+alt]=paired([flip(site,i) for i in cells],[flip(k,i) for i in cells])
            if site=='D':
                for word in [True,False]:
                    w=[i['seq']for i in ix if i['targetShared']==word and G[i['seq']]['D']['text']!=b[i['seq']]['text']]
                    out['sameToken'+str(word)]=[len(w)]+[sum(G[i][k]['text']==b[i]['text']for i in w) for k in ['sameD','otherD']]
        return out
    res={k:stats(x)for k,x in [('all',branches),('primary',[r for r in branches if r['primary']]),('primaryNoEcho',[r for r in branches if r['primary']and not b[r['seq']]['echo']])]}
    print(res);write(R/'review.json',res)
if __name__=='__main__':
    doc=read(R/'panel.json');readpanel=[[x[j]for j in span]for x,span in zip(doc['seq'],doc['spans'])]
    main()
