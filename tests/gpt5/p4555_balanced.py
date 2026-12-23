"""Exposure-aware, register-length balanced panel on new no-list question frames."""
from p4555_base import *
ORIGIN='07247994b3a613e50109c2ef20f8bd898c8d8081f3c901707c224fe2d45095b5'
def build():
    require(sha(BASE/'p4549/roster/local/cases.json')==ORIGIN,'previous roster')
    a=panel();seen={s for v in a['recs'] for s in v['subj']}
    devfamilies={v['family'] for v in a['recs']if v['part']=='dev'}
    fresh=[v for v in cases()['eval']['items']if v['plain'] and not seen.intersection(v['subj'])]
    require(len(fresh)==289 and not any(v['family']in devfamilies for v in fresh),'disjoint')
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    def ids(s):return tok.encode(s,add_special_tokens=False).ids
    pre=['Flower records from a field guide.\nPlant species\n','What color do the flowers of this species usually have?\nName\n']
    post='\nTypical flower color: "'
    rows=[];items=[]
    for i,v in enumerate(fresh):
        items.append(dict(part='new',same=v['key']=='same',**{x:v[x]for x in ['subj','names','gold','family','genus','code']}))
        for j in range(8):
            r=1-j//2%2;s=pre[j//4];name=v['names'][j%2][r];head=ids(s);text=s+name+post
            tokens=ids(text);m=len(head);u=m+len(v['token'][r][j%2]);end=len(tokens)-1
            require(tokens==head+v['token'][r][j%2]+ids(post)and end-u==6 and end<64,'match span')
            rows.append(dict(i=i,j=j,ids=tokens,pos=[0,0,0,0,m,u-1,u,end],text=text))
            if j%2:require(rows[-1]['pos']==rows[-2]['pos'],'same length')
    return dict(items=items,rows=rows)
def run(d,store):
    z=build();v=z['items']
    print(meta49(v),'same',sum(x['same']for x in v),len(set(s for x in v for s in x['subj'])))
    if store:save(d/'input.json',z)
    else:require(read(d/'input.json')==z,'panel')
if __name__=='__main__':
    spec=dict(SPEC,previous=ORIGIN,extra="All P4549 evaluation pairs with both cue forms length-matched within pair, no cross-type trigram or token sharing, and no species used for selection or main/assay in this phase. Old plant material, two new prefixes with the same seven suffix tokens, no list. Not an independent sample or a pure manipulation of length. No form-specific gold filtering. Keep separate from list results.")
    calc(protocol('balanced',spec,['balanced'],['panel','effects']),run)
