from p4549_base import *
import re
def tri(v):
    s=re.sub('[^a-z]','',v.lower())
    return {s[j:j+3]for j in range(len(s)-2)}
def choose(records,limit):
    rng=np.random.default_rng(4549);a=defaultdict(list)
    for idx in rng.permutation(len(records)):a[records[idx]['genus']].append(int(idx))
    out=[]
    while len(out)<min(limit,len(records)):
        for group0 in a.values():
            if group0:out.append(group0.pop())
            if len(out)==limit:break
    return out
def run(d,store):
    p,q,m=meta();u=m['U'];tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    def name(i,r):
        v=q[int(u[i,r,0])]
        return v['ids'][v['start']:v['pos'][0]+1]
    def pool(key):
        rows=[]
        for i,j in m['pair'][m['scope_'+key]]:
            subj=[int(i),int(j)]
            n=m['names'][subj].tolist()
            t=[[name(z,r)for z in subj]for r in range(2)]
            if any(len(a)!=len(b)for a,b in t):continue
            require(not set(t[0][0]+t[0][1])&set(t[1][0]+t[1][1]),'cross overlap')
            require(t[0][0]!=t[0][1]and t[1][0]!=t[1][1],'identity collision')
            chars=[tri(n[0][r])|tri(n[1][r])for r in range(2)]
            codes=[q[int(u[z,0,0])]['code']for z in subj]
            rows.append(dict(subj=subj,names=n,token=t,code=codes,gold=m['gold'][subj].tolist(),family=str(m['family'][i]),genus=str(m['gen'][i]),plain=not bool(chars[0]&chars[1]),key=key,ids=u[subj].tolist()))
        return rows
    dev=pool('devClean');ev=pool('primary')+pool('same')
    require(len(ev)==726 and sum(v['key']=='primary'for v in ev)==413 and len(dev)>=64,'counts')
    dev=[dev[j]for j in choose(dev,144)]
    require(not set(v['family']for v in dev)&set(v['family']for v in ev),'families')
    # Combine both reference strata in a fixed balanced mechanistic panel.
    keep=choose(ev[:413],64)+[413+i for i in choose(ev[413:],64)]
    def line(a,b,c):
        s='Plant list\n'+a+'\n'+b+'\nTarget plant\n'+c+'\nTypical flower color: "'
        return s
    docs={}
    for part,items in [('dev',dev),('eval',ev)]:
        rep=choose(items,48 if part=='dev' else 64)
        cases0=[]
        for index in list(range(len(items)))+rep:
            repeat=len(cases0)>=len(items)*8
            v=items[index];n=v['names'];t=v['token']
            for r in range(2):
                cr=r if repeat else 1-r
                for order in range(2):
                    for cue in range(2):
                        text=line(n[order][r],n[1-order][r],n[cue][cr])
                        a,b,c=t[r][order],t[r][1-order],t[cr][cue]
                        ids=tok.encode(text,add_special_tokens=False).ids
                        parts=['Plant list\n','\n','\nTarget plant\n','\nTypical flower color: "']
                        pre,sep,mid,end=[tok.encode(s,add_special_tokens=False).ids for s in parts]
                        require(ids==pre+a+sep+b+mid+c+end and len(ids)<=64,'token span '+text)
                        x=len(pre);y=x+len(a)+len(sep);z=y+len(b)+len(mid)
                        pos=[x,x+len(a),y,y+len(b),z,z+len(c)-1,z+len(c),len(ids)-1]
                        cases0.append(dict(i=index,r=r,o=order,cue=cue,repeat=repeat,ids=ids,pos=pos))
            rows=cases0[-8:]
            for k,v0 in enumerate(rows):
                require(v0['pos']==rows[k^1]['pos']==rows[k^2]['pos'],'position')
                for j0,y0 in enumerate(v0['ids']):
                    a,b,c,e,s,f,_,_=v0['pos']
                    if not s<=j0<=f:require(rows[k^1]['ids'][j0]==y0,'target')
                    if not (a<=j0<b or c<=j0<e):require(rows[k^2]['ids'][j0]==y0,'order')
        docs[part]=dict(items=items,rows=cases0,rep=rep,keep=keep if part=='eval'else [],example=text)
        print(part,len(items),len(cases0),len(set(x['family']for x in items)),len(set(x['genus']for x in items)),sum(x['plain']for x in items),max(len(x['ids'])for x in cases0),flush=True)
    docs['power']=check_phase(.05,len(set(z for r in ev for z in r['subj'])),.1)
    if store:save(d/'cases.json',docs)
    else:require(read(d/'cases.json')==docs,'cases')
if __name__=='__main__':calc(protocol('roster',SPEC49,['material']),run)
