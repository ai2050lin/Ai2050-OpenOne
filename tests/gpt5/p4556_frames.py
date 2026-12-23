"""Matched focus cues. Only the order of two one-token nouns changes."""
from p4556_base import *
def run(d,store):
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    def ids(s):return tok.encode(s,add_special_tokens=False).ids
    doc=data()
    pre=['Focus on the flowers, not the leaves.\nPlant species\n','Focus on the leaves, not the flowers.\nPlant species\n']
    a,b=map(ids,pre)
    require(sorted(a)==sorted(b)and len(a)==len(b) and sum(x!=y for x,y in zip(a,b))==2,'order')
    rows=[]
    for j,h in enumerate(doc['rows']):
        f=j//2%2;lo,hi=h['pos'][4:6];span=h['ids'][lo:hi+1]
        s=pre[f]+doc['subjects'][j//4]['names'][1-j%2]+doc['post']
        v=ids(s);m=len(a);u=m+len(span)
        require(len(v)==u+7 and v[m:u]==span and v[u:]==h['ids'][hi+1:]and len(v)<=64,'same')
        rows.append(dict(ids=v,pos=[0,0,0,0,m,u-1,u,u+6]))
    ans=dict(prefix=pre,rows=rows)
    print(pre,a,b,len(rows))
    if store:save(d/'frame.json',ans)
    else:require(read(d/'frame.json')==ans,'same')
if __name__=='__main__':
    spec=dict(SPEC,frames="Two new ordinary English question prefixes interchange just flowers and leaves. Same implicit flower-color answer suffix, names, slots and locations, no colors supplied. Opposed focus can create conflict; never score leaf color or reasoning. Effect specific to prompt. Direct retrieval vs prefix modulation studied separately.")
    calc(protocol('frames',spec,['frames'],['material']),run)
