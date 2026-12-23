"""Deduplicate prompts. Same contexts for the old and family-disjoint panels."""
from p4556_base import *
def build():
    old=read(SRC55/'balanced/local/input.json')
    bank={};pairs=[];orig=cases()['dev']['items']
    stem=old['rows'][0]['text'].split(old['items'][0]['names'][0][1])[0]
    prefix=[stem,old['rows'][4]['text'].split(old['items'][0]['names'][0][1])[0]]
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    def ids(s):return tok.encode(s,add_special_tokens=False).ids
    post='\nTypical flower color: "'
    for part,items in [('old',old['items']),('ext',[x for x in orig if x['plain']])]:
        for j,r in enumerate(items):
            same=r['gold'][0]==r['gold'][1]
            require(same==(r['same']if part=='old'else r['key']=='same'),'gold')
            for h,key in enumerate(r['code']):
                unit=dict(code=key,part=part,family=r['family'],genus=r['genus'],names=r['names'][h],gold=r['gold'][h])
                if key in bank:require(bank[key]==unit,'identity')
                bank[key]=unit
            pairs.append(dict(part=part,same=same,family=r['family'],genus=r['genus'],code=r['code']))
    subjects=sorted(bank.values(),key=lambda x:(x['part']!='old',x['genus'],x['code']))
    index={v['code']:j for j,v in enumerate(subjects)}
    require(len(index)==346 and len(pairs)==356 and not set(r['family']for r in pairs[:289])&set(r['family']for r in pairs[289:]),'overlap')
    rows=[]
    for i,r in enumerate(subjects):
        for f in [0,1]:
            for a in [1,0]:
                name=r['names'][a];s=prefix[f]+name+post
                tokens=ids(s);m=len(ids(prefix[f]));u=m+len(ids(name))
                require(ids(prefix[f])+ids(name)+ids(post)==tokens and len(tokens)==u+7 and len(tokens)<=64 and 2<=u-m<=m,'visibility')
                rows.append(dict(ids=tokens,pos=[0,0,0,0,m,u-1,u,u+6]))
    for j,r in enumerate(pairs):
        i,k=r['ids']=[index[c]for c in r['code']]
        for h in range(4):
            require(rows[4*i+h]['pos']==rows[4*k+h]['pos'],'length')
            if j<289:
                for owner,b in enumerate([i,k]):
                    z=old['rows'][j*8+h*2+owner]
                    require(rows[4*b+h]=={key:z[key]for key in ['ids','pos']},'replay')
    return dict(subjects=subjects,pairs=pairs,rows=rows,prefix=prefix,post=post)
def run(d,store):
    x=build()
    if store:save(d/'inputs.json',x)
    else:require(data()==x,'material')
    print(len(x['rows']),x['prefix'],[meta49([v for v in x['subjects']if v['part']==tag])for tag in ['old','ext']])
if __name__=='__main__':
    calc(protocol('material',dict(SPEC,materials='P4555 no-list n=289 plus every one of P4549 dev 67 plain pairs unused for the P4555 solo comparison. Do not pool. Preserve original tokenization and both natural prefixes.'),['material']),run)
