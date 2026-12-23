"""Separate frame stability, identity and last-token confounds before output projection."""
from p4561_support import *
def run(d,store):
    a,r,ix=bank();k=kernel();sub=masks61(k);w=k['wrong'];val=field('donor')['terminal']
    scope=np.arange(1336);end=np.array([t['ids'][t['pos'][5]]for t in r])
    identical=(end==end[w.repeat(4)*4+scope%4]).reshape(334,4)
    sub.update(sameEnd=sub['known']&identical.all(1),differentEnd=sub['known']&~identical.any(1))
    X=np.load(SRC59/'retest/local/names0.npy',mmap_mode='r')[ix].reshape(1336,-1).astype(float)
    data=dict(emb=X)
    for z,l in enumerate([0,2]):
        for j,h in enumerate(ranks()[l][:2]):data[f'B{l}H{h}']=val[z,:,j].astype(float)
        data['pair'+str(l)]=val[z].reshape(1336,-1).astype(float)
    data['four']=val.transpose(1,0,2,3).reshape(1336,-1).astype(float)
    scores=[];pairs=[]
    for mode,mask in sub.items():
        for meta,i,agg in records(a,mask):
            for flip,typ in [(1,'focus'),(2,'alias'),(3,'both')]:
                true=(scope^flip);fake=w.repeat(4)*4+true%4
                for name,x in data.items():
                    y=x/np.linalg.norm(x,axis=1,keepdims=True).clip(min=1.e-14)
                    def sim(j):return (y*y[j]).sum(1).reshape(334,4)
                    own=sim(true);wrong=sim(fake)
                    hit=score49(own-wrong)
                    lex=score49((end==end[true]).astype(float)-(end==end[fake])).reshape(334,4)
                    if name=='emb':base=hit
                    def avg(z):return z[i].mean(1)
                    scores.append(add(dict(**meta,sample=mode,feature=name,test=typ),agg,
                        dict(own=avg(own),wrong=avg(wrong),delta=avg(own-wrong),hit=avg(hit),chance=avg(hit)-.5,
                             vsEmbed=avg(hit-base),vsEnd=avg(hit-lex),lex=avg(lex)),{}))
    report(d,store,dict(paths=scores))
if __name__=='__main__':
    calc(protocol('geometry',dict(SPEC,method='Exploratory donor diagnostic: raw uncentered cosine of final-piece pre-O attention output per selected head, pair and four concatenated. Forced rank own vs same-genus same-hue donor, with changed focus/name/both, half ties. Compare with last ID and static summed embedding on same examples. Not a trained decoder. Require positive paired lower bounds vs chance and embedding on strict and equal to consider native name invariance; stability across focus alone does not suffice.'),['geometry','support','impact','heads'],['donor','support']),run)
