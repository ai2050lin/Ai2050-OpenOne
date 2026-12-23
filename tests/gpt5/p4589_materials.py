from p4589_score import *
def package():
    td=D/'test1/local';validate(td)
    z=np.load(td/'scores.npz')
    y=z['full'].reshape(len(test),4,11)
    vote=z['top'].reshape(len(test),4)
    ok=(y.argmax(-1)==label[:,None]).all(1)
    choices=ix['choices']
    live=np.array([r['hits']==4 and r['original']==4 and ok[i]and np.isin(vote[i],choices[r['gold']]).all()for i,r in enumerate(test)])
    cases=list(csv.DictReader((D/'majority.csv').open(encoding='utf-8-sig')))
    Eset=set(E);same=[];seen=set();selected=[];left=[]
    def detail(i):
        x=test[i]
        return dict(id=x['id'],names=x['names'],token=x['token'],family=x['family'],genus=x['genus'],role='E' if i in Eset else 'W' if i in set(W)else 'C',
          color=HUES[x['gold']],strong=x['strong'],top=[HUES[j]for j in y[i].argmax(-1)],old=x['hits'],oldVocab=x['original'],currentVocab=vote[i].tolist(),current=bool(ok[i]),verified=bool(live[i]),worst=float(np.min(y[i,:,label[i]]-np.delete(y[i],label[i],axis=1).max(-1))))
    detail0=[detail(i)for i in range(len(test))]
    for i,j in itertools.combinations(np.flatnonzero(live),2):
        if gen9[i]!=gen9[j]or label[i]!=label[j]:continue
        tokens=lambda i,j:set(test[i]['token'][0])&set(test[j]['token'][1])
        gap=[abs(len(a)-len(b))for a,b in zip(test[i]['token'],test[j]['token'])]
        clean=not(tokens(i,j) or tokens(j,i))
        same.append(dict(left=test[i]['id'],right=test[j]['id'],genus=gen9[i],color=HUES[label[i]],crossClean=bool(clean),bothStrong=bool(test[i]['strong']and test[j]['strong']),maxLenDiff=max(gap),minMargin=min(detail0[i]['worst'],detail0[j]['worst']),testedEW=bool(any({x,y}=={i,j}for x,y in zip(E,W)))))
    same.sort(key=lambda a:(not a['crossClean'],not a['bothStrong'],a['maxLenDiff'],a['left'],a['right']))
    for pair in same:
        ids={pair['left'],pair['right']}
        if ids&seen or not pair['crossClean']:continue
        selected.append(pair);seen|=ids
    for i in np.flatnonzero(live):
        if i not in Eset:continue
        refs=[test[j]['id']for j in np.flatnonzero(live)if gen9[j]==gen9[i] and label[j]==ref[i]]
        if refs:left.append([test[i]['id'],refs])
    need(not left,'strong examples changed')
    doc0=dict(criteria='Behavior only. Old P4534 and test1 both 4/4 under group and vocabulary scoring. Not an identity or edit certificate. selected is a greedy disjoint panel, not a maximum matching.',eligible=[a for a in detail0 if a['verified']],strongDifferent=left,pairs=same,selected=selected,rows=detail0)
    save(D/'materials.json',doc0)
    with (D/'protection.csv').open('w',encoding='utf-8-sig',newline='')as file:
        wr=csv.writer(file);wr.writerow(['disjoint',*same[0],'leftName','leftAlias','rightName','rightAlias'])
        for p in same:wr.writerow([int(p in selected),*p.values(),*test[ix9[p['left']]]['names'],*test[ix9[p['right']]]['names']])
    print(len(doc0['eligible']),len(same),len(selected),len({v['genus']for v in selected}),[(v['left'],v['right'],v['bothStrong'])for v in selected])
if __name__=='__main__':package()
