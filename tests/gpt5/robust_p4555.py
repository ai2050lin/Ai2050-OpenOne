"""Supplement after P4555. Alias assignment sensitivity; no new forwards."""
from p4555_base import *
import re
from collections import defaultdict
AUDIT='103ce51397b09e7ce0d0f9e1c4ed1e1aaa1849922fc387140eef02312e9b2764'
def normalized(s):return re.sub('[^a-z]','',s.lower())
def grams(s,k):
    s=normalized(s)
    return Counter(s[j:j+k]for j in range(len(s)-k+1))
def lex(r,k):
    def cos(a,b):
        A=grams(a,k);B=grams(b,k)
        return sum(v*B[u]for u,v in A.items())/np.sqrt(sum(v*v for v in A.values())*sum(v*v for v in B.values()))
    (a,b),(c,d)=r['names']
    return cos(a,b)+cos(c,d)-cos(a,d)-cos(c,b)
def run(d,store):
    items=read(D/'balanced/local/input.json')['items'];n=len(items)
    f=field('dose');sim=f['sim'][-n:].astype(float)
    natural=f['score'][-n:,...,0,:]
    a=np.array([score49(np.array([lex(x,k)for x in items]))for k in [1,2]])
    ll=np.array([(len(normalized(x[0]))-len(normalized(y[0])))*(len(normalized(x[1]))-len(normalized(y[1])))for x,y in [r['names']for r in items]])
    bins=[(x['genus'],tuple(sorted(x['code'])),j)for j,x in enumerate(items)]
    require(len(set(b[1]for b in bins))==n,'duplicate pair')
    def choose(rule):
        keep=[];used=set()
        for genus,code,j in sorted(bins):
            key=set(code) if rule=='plants'else {genus}
            if not used&key:keep.append(j);used|=key
        return np.array(sorted(keep))
    dup=defaultdict(list)
    for j,r in enumerate(items):
        for h,s in enumerate(r['code']):dup[s].append((j,h))
    records=[]
    maximum=0
    for key,adj in sorted(dup.items()):
        ids=[j for j,h in adj]
        raw=np.stack([natural[j,:,:,h]for j,h in adj])
        maximum=max(maximum,float(np.ptp(raw,0).max()))
        records.append(dict(code=key,genus=items[ids[0]]['genus'],opponents=len(ids),**{
            'hs'+str(l):int((sim[ids,j]>0).all())for j,l in enumerate([0,4,8,12,16,20])}))
    rows=[];multi=[]
    for rule,idx in [('all',np.arange(n)),('genus',choose('genus')),('plants',choose('plants')),
        ('bigramNoWin',np.flatnonzero(a[1]<=.5)),('same',np.flatnonzero([x['same']for x in items])),
        ('diff',np.flatnonzero([not x['same']for x in items]))]:
        vs=[items[j]for j in idx];agg=group49(vs)
        for j,l in enumerate([0,4,8,12,16,20]):
            val=score49(sim[idx,j]).mean(1);emb=score49(sim[idx,0]).mean(1)
            both=(sim[idx,j]>0).all(1)
            rows.append(add(dict(rule=rule,**meta49(vs),hs=l,bothRaw=int(both.sum()),maxRepeat=maximum),agg,
                dict(match=val,gain=val-emb,unigram=a[0,idx],bigram=a[1,idx],chars=score49(ll[idx]),vsBi=val-a[1,idx],
                positive=both.astype(float),strictGain=both.astype(float)-(sim[idx,0]>0).all(1)),{}))
    for l in [0,4,8,12,16,20]:
        for k in [1,2,3,4]:
            use=[v for v in records if v['opponents']>=k]
            multi.append(dict(hs=l,minimum=k,n=len(use),genera=len(set(v['genus']for v in use)),passBoth=sum(v['hs'+str(l)] for v in use)))
    check41(d,'comparison.csv',rows,store);check41(d,'multi.csv',multi,store);check41(d,'plants.csv',records,store)
    print([x for x in multi if x['hs']in [0,16] and x['minimum']==3],maximum)
if __name__=='__main__':
    require(sha(D/'final.json')==AUDIT,'base audit')
    p=protocol('robust',dict(SPEC,main=AUDIT,extra="Post-selection sensitivity on hs16 and other steps. No-list within-genus A vs B, compare to letter-count and bigram frequency cosine assignment and length, same/other color. First by unordered alphabetical codes per genus; disjoint greedy in same order. Multiple opponents require every available binary contrast positive for both prefixes. Not independent or multiclass. Repeated natural score consistency."),[],['dose','locality','balanced'])
    p['code']['robust_p4555.py']=sha(HERE/'robust_p4555.py')
    calc(p,run)
