from p4590_base import *
def mode(v):
    hi=np.flatnonzero(v==np.max(v))
    return int(hi[0]) if len(hi)==1 else None
def atlas():
    check90()
    old=jsonread(BE.parent.parent/'offline_plan.json')
    need(old['snapshot']['hashes']==ix['snapshot']['hashes'],'snapshot')
    pool=jsonread(P89/'pool.json')['rows']
    colors=np.array(HUES)
    data=np.load(BE);obs=data['obs'][...,:11].astype('f8')
    natural=data['top']
    need(len(pool)==len(obs)==1931,'size')
    labels=np.array([r['gold']for r in pool]);gen=np.array([r['genus']for r in pool]);ok=np.array([r['clean']for r in pool])
    votes=np.eye(11)[obs.argmax(-1)]
    ids=np.array([r['id']for r in pool]);idmap={k:i for i,k in enumerate(ids)}
    need(all(int((obs[i].argmax(-1)==a['gold']).sum())==a['hits']for i,a in enumerate(pool)),'align')
    block=np.isin(ids,np.array(doc['triples']).ravel())
    def info(k):
        if not len(k):return dict(n=0,model=None,truth=None,strict=False)
        v=votes[k].sum((0,1,2));t=np.bincount(labels[k],minlength=11)
        h=mode(v);p=mode(t);y=obs[k].mean((0,1,2))
        return dict(n=len(k),model=h,truth=p,strict=bool(v.max()>v.sum()/2),catStrict=bool(t.max()>t.sum()/2),frac=float(v.max()/v.sum()),votes=v.astype(int).tolist(),counts=t.tolist(),center=(y-y.mean()).tolist(),forms=[mode(u)for u in votes[k].sum((0,2))],frames=[mode(u)for u in votes[k].sum((0,1))],vocab=mode(np.bincount(natural[k][natural[k]>=0].astype(int),minlength=11)))
    genus={};leave={};csvs=[];lo=[]
    name=lambda k:'NA' if k is None else HUES[k]
    for g in sorted(set(gen)):
        u=np.where((gen==g)&ok)[0];z=info(u);ex=info(u[~block[u]])
        genus[g]=dict(all=int((gen==g).sum()),clean=z,excluded=ex)
        csvs.append([g,int((gen==g).sum()),len(u),name(z['model']),name(z['truth']),z.get('frac'),*map(name,z.get('forms',[None]*2)),*map(name,z.get('frames',[None]*2)),name(z.get('vocab')),ex['n'],name(ex['model']),*z.get('votes',['']*11),*z.get('center',['']*11)])
        for i in np.where(gen==g)[0]:
            hit=info(u[u!=i]);leave[ids[i]]=hit
            lo.append([ids[i],g,ok[i],hit['n'],name(hit['model']),name(hit['truth']),hit['strict'],hit.get('frac'),*map(name,hit.get('forms',[None]*2)),HUES[labels[i]],pool[i]['hits']])
    for title,head,table in [('atlas',['genus','raw','clean','model','catalog','share','latin','alias','t0','t1','vocab','excludeN','excludeModel',*['count_'+v for v in HUES],*['center_'+v for v in HUES]],csvs),('leave',['id','genus','clean','peers','model','catalogMode','strict','share','latin','alias','gold','hits'],lo)]:
        with (D/(title+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(head);w.writerows(table)
    sub=[z['clean']for z in genus.values() if z['clean']['n']>=3 and z['clean']['model']is not None]
    report=dict(clean=int(ok.sum()),genera=len(genus),supported=len(sub),strict=sum(v['strict']for v in sub),match=sum(v['model']==v['truth']for v in sub),catalogUnique=sum(v['truth']is not None for v in sub),formBoth=sum(None not in v['forms']for v in sub),formsAgree=sum(v['forms']==[v['model']]*2 for v in sub))
    globalPref={g:mode(votes[(gen!=g)&ok].sum((0,1,2)))for g in genus}
    save(D/'atlas.json',dict(summary=report,genera=genus,loo=leave,globalPref=globalPref,source=sha(BE),prior=sha(P89/'pool.json')))
    print(report,'SAEL6',leave['SAEL6'],genus[gen[idmap['SAEL6']]]['excluded'])
    tk=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    frames=[('Plant catalog.\nSpecies\n','\nTypical blossom color: "'),('Plant record.\nSpecies\n','\nUsual flower color: "')]
    ts=test+[z for z in pool if z['genus'].endswith('|Salvia')and z['clean']and z['id']not in ix9]
    rr=[]
    for i,x in enumerate(ts):
        for j,w in enumerate(x['names']):
            for f,(pre,post)in enumerate(frames):
                t=x['token'][j];s=pre+w+post;ids0=tk.encode(s).ids
                need(len(tk.encode(pre).ids)==5 and len(ids0)==12+len(t) and ids0[5:-7]==t,'position')
                rr.append(dict(id=x['id'],form=j,frame=f,item=i,start=5,end=5+len(t),ids=ids0,text=s))
    need(not {z['family']for z in ts}&{z['family']for z in doc['train']},'family')
    save(D/'panel.json',dict(test=ts,rows=rr,base=len(test),frames=frames,triples=doc['triples'],atlas=sha(D/'atlas.json'),protocol=sha(D/'protocol.md')))
    print(len(ts),len(rr))
if __name__=='__main__':atlas()
