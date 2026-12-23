from p4588_material import *
def make88():
    rr=catalog();lookup={z['id']:z for z in rr};pool=defaultdict(list)
    ids={x['id'] for x in plants}
    for r in rr:
        if r['id']not in ids:pool[r['genus']].append(r)
    tok=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    pairs=[];examples=[];sp={};noref=0
    for i,r in enumerate(plants):
        a=lookup[r['id']]
        need(all(a[k]==r[k]for k in ('family','gold','genus','names')),r['id'])
        name=r['names'][0];genus=name.split()[0];n=len(tok.encode(genus).ids)
        need(genus.lower()==r['genus'].split('|')[-1].lower() and tok.decode(r['token'][0][:n])==genus and n<len(r['token'][0]),name)
        sp[str(i)]=[n,max(1,min(len(r['token'][1])-1,round(len(r['token'][1])*n/len(r['token'][0]))))]
        ref=pool[r['genus']]
        if len(ref)<3:continue
        hist=Counter(x['gold']for x in ref)
        h,count=hist.most_common(1)[0]
        if count*2<=len(ref):continue
        if h==r['gold']:continue
        match=[j for j in range(N) if gen[j]==gen[i] and gold[j]==h]
        def cost(j):
            diff=abs(length[4*i:4*i+4:2]-length[4*j:4*j+4:2])
            return (int(diff.max()),int(diff.sum()),plants[j]['id'])
        u=min(match,key=cost) if match else None
        ex=dict(e=i,c=u,major=h,rare=r['gold'],id=r['id'],family=fam[i],genus=gen[i],counts={str(a):v for a,v in hist.items()},ref=[r['id']for r in ref],share=count/len(ref))
        examples.append(ex)
        if u is not None:pairs.append(ex)
    used=sorted({r[k]for r in pairs for k in ['e','c']})
    need(len(examples)==96 and len(pairs)==75,'coverage')
    print(len(used),len(set(r['family']for r in pairs)),len(set(r['genus']for r in pairs)),Counter(r['family']for r in pairs))
    print('splits',[(plants[i]['names'],sp[str(i)])for i in used[:2]])
    save(D/'selection.json',dict(examples=examples,pairs=pairs,used=used,split=sp,panel=sha(PP),questions=sha(QQ),plan=sha(D77.parent/'offline_plan.json'),tokenizer=sha(b.MODEL/'tokenizer.json')))
if __name__=='__main__':make88()
