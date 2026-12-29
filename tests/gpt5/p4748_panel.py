from p4748_sources import *
answers=vocab[:11]+['tree','bush','herb','vine']
def build():
    p=read(prior/'panel.json');raw=list(csv.DictReader(US.open(encoding='utf8')))
    items=[]
    for q in ['fruit','habit']:
        for i,a in enumerate(p):
            r=raw[a['id']-2];assert r['common_name'].strip()==a['names'][1]
            value=r['Fruit/Seed Color'].lower() if q=='fruit' else dict(Tree='tree',Shrub='bush',Vine='vine',**{'Forb/herb':'herb'}).get(r['growth_habits'])
            if value not in (answers[:11] if q=='fruit'else answers[11:]):continue
            items.append(dict(a,source=i,q=q,gold=answers.index(value),raw=r['growth_habits']if q=='habit'else r['Fruit/Seed Color']))
    return items
def encode(k,items):
    tok=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    cols=[tok.encode(' '+c,add_special_tokens=False).ids for c in answers];assert all(len(v)==1 for v in cols)
    rows=[]
    for test,(pre,fruit,habit) in enumerate([('Plant: ','\nTypical fruit or seed color:','\nGrowth habit (tree, bush, herb, vine):'),
                    ('Species: ','\nIts fruits or seeds are usually','\nChoose from herb, vine, tree, bush. Plant type:')]):
        for i,a in enumerate(items):
            for form,name in enumerate(a['names']):
                text=pre+name+(fruit if a['q']=='fruit'else habit)
                t=tok.encode(text)
                span=[j for j,(l,h) in enumerate(t.offsets)if h>len(pre)and l<len(pre)+len(name)]
                assert span and span[-1]<len(t.ids)-1
                rows.append(dict(group=i,test=test,name=name,text=text,form=form,q=a['q'],gold=a['gold'],ids=t.ids,N=span))
    doc=dict(model=describe(k),windows=windows[k],rows=rows,cols=cols)
    write(R/(k+'.json'),doc);print(k,len(rows),max(len(r['ids'])for r in rows))
def match(k,doc,cal):
    items=read(R/'items.json');n=len(items);rows=doc['rows']
    g=np.array([r['gold']for r in rows[:2*n]])
    hit=np.where(g<11,cal[:,:11].argmax(1),cal[:,11:].argmax(1)+11)==g
    old=np.load(prior/k/'natural.npz')['logits'][0].reshape(2,2,416,2,15)[0]
    prevp=read(prior/'panel.json')
    ok=np.array([(old[0,i,:,:11].argmax(1)==v['color']).all()and(old[1,i,:,11:].argmax(1)+11==v['season']).all()for i,v in enumerate(prevp)])
    score=hit.reshape(n,2).all(1).astype(int)*2+ok[[v['source'] for v in items]]
    length=np.array([len(r['N'])for r in rows[:2*n]]).reshape(n,2)
    pairs=np.full((n,2),-1,dtype=np.int64)
    for mode in range(2):
        count=Counter()
        for i in sorted(range(n),key=lambda i:(-score[i],i)):
            a=items[i]
            opts=[j for j,b in enumerate(items)if i!=j and (a['q'],a['color'],a['season'])==(b['q'],b['color'],b['season']) and (a['gold']==b['gold'])==bool(mode)and count[j]<3]
            if not opts:continue
            j=min(opts,key=lambda j:(-score[j],a['family']!=items[j]['family'],abs(length[i]-length[j]).sum(),count[j],j))
            pairs[i,mode]=j;count[j]+=1
    return pairs,score
if __name__=='__main__':
    if 'seal'in sys.argv:
        files=[*src.glob('p4748*.py'),*R.glob('*.json'),R/'protocol.md',prior/'final.json',*[R/k/'prediction.json'for k in MODELS]]
        assert not(R/'seal.json').exists() and len(read(R/'verified.json'))==319
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    else:
        a=build();print(Counter(v['q']for v in a))
        write(R/'items.json',a)
        for k in MODELS:encode(k,a)
