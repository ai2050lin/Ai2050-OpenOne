from p4590_compare import *
def screen():
    check90();pool=jsonread(P89/'pool.json')['rows']
    atlas=jsonread(D/'atlas.json');a=atlas['loo']
    seen={k for z in doc['triples']for k in z}
    eligible=[u for u in pool if u['clean']and a[u['id']]['n']>=3 and a[u['id']]['model']!=None]
    conflict=[u for u in eligible if a[u['id']]['model']!=u['gold']]
    good=[u for u in pool if u['clean'] and u['hits']==4]
    def vocab(u):return u['original']==4
    out=[];stats0=Counter()
    for u in conflict:
        if u['hits']!=4:continue
        key=u['id'];k=u['genus'];p=a[key];c=p['model'];g=u['gold']
        S=[v for v in good if v['genus']==k and v['gold']==c]
        W=[v for v in good if v['genus']==k and v['gold']==g and v['id']!=key]
        def ids(q):return ' '.join(v['id']for v in q)
        agree=p['forms']==[c,c]
        strict=p['strict'] and agree
        for tag,ok in [('strict',p['strict']),('bothForms',agree),('strictForm',strict),('vocab',vocab(u)),('vocabStrong',vocab(u)and u['strong']),('near',bool(W)),('peer',bool(S)),('both',W and S),('strictTriple',strict and S and W),('strictDual',strict and vocab(u) and any(map(vocab,S))and any(map(vocab,W)))]:
            stats0[tag]+=int(bool(ok))
        out.append([key,*u['names'],k,HUES[g],HUES[c],p['frac'],p['n'],int(agree),int(vocab(u)),int(u['strong']),int(key in seen),ids(S),ids(W)])
    with (D/'exceptions.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f);w.writerow(['id','name','alias','genus','target','model','share','peers','agreeForms','vocab4','strong','inTriples','modelColorPeers4','sameColorPeers4']);w.writerows(out)
    report=dict(eligible=len(eligible),discordant=len(conflict),hits4=len(out),genera=len(set(r[3]for r in out)),criteria=dict(stats0))
    print(report);save(D/'screen.json',report)
if __name__=='__main__':screen()
