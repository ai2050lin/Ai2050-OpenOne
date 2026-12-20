"""Exact physical input map back to frozen sources, with whole family assignments."""
import p4524_base
from p4531_base import *
def material31(q,log):
    ori,r,rest=source30();O=panel28(O29);M=panel28(M30);X=panel28(K30)
    _,m=samples29();_,t,_,_=bank27(q)
    original=m['origin'][:164,[0,2]].reshape(-1,2)
    extra=np.array([[5,int(i*4+h)]for i in t['idx']for h in range(4)])
    origin=np.vstack([ori,original,extra])
    owner=panel28(J30)['owner'];need(len(origin)==len(owner)==8208 and np.array_equal(ori,M['origin']),'order')
    bound=X['allProduct_bounds'];group=np.where(bound[:,0]<=1e-7,0,np.where(bound[:,3]<.50,1,2))
    need(np.bincount(group).tolist()==[40,110,14],'strata')
    refs=[read(d/'questions.json')for d in DIR30];refs[1]=[v for v in refs[1]if v['old']<0]
    tpl=templates25();tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    records=[];rows=[];docs=[]
    for v in (r[:164],rest,t['a']):
        for row in v:records.append({k:row[k]for k in ['family','genus','code','color','taxon']})
    need(len(records)==1931 and len(set(v['code']for v in records))==1931,'species')
    dev=split31([v['family']for v in r[:164]])
    dev|=split31([v['family']for v in records if v['family']not in {a['family']for a in r[:164]}])
    train=np.array([v['family']in dev for v in records])
    ids=np.r_[owner[:484],np.repeat(np.arange(164,1776),4),np.repeat(np.arange(164),4),np.repeat(np.arange(1776,1931),4)]
    need(np.array_equal(np.where(ids<164,ids,-1),owner),'mapping')
    for j,(d,k)in enumerate(origin):
        v=refs[d][k];txt=v['text'];name=txt.split('Plant name:\n')[1].split('\n')[0]
        row=records[ids[j]]
        if j<484:target=r[j//2]['historical']
        elif j<6932:target=rest[(j-484)//4]['taxon' if j%4<2 else 'alias']
        elif j<7588:target=r[ids[j]]['taxon'if j%4<2 else 'common']
        else:target=t['a'][ids[j]-1776]['taxon'if j%4<2 else 'alias']
        u=tpl[j%2];enc=tok.encode(txt,add_special_tokens=False)
        need(name==target and txt==u['text'].replace(u['taxon'],target)and enc.ids==v['ids'],'text '+str(j))
        sp=tok.encode(name,add_special_tokens=False).ids
        a,b0,c,e=map(int,v['pos']);begin=a-len(sp)+1
        need(enc.ids[begin:a+1]==sp and (a<b0)==(j%2==0) and c==max(a,b0)+1 and c<e==len(enc.ids)-1<64,'span')
        docs.append(dict(text=txt,ids=enc.ids,pos=v['pos'],start=begin,name=name,code=row['code']))
    need(len(set(v['text']for v in docs))==8208,'unique text')
    need(all(all(docs[x][k]==v[k]for k in docs[x] if k!='start') for x,v in zip(M['used'],read(M30/'local/questions.json'))),'anchor')
    log('tokens',1,3)
    for i,v in enumerate(records):
        rows.append(dict(**v,id=i,development=bool(train[i]),target=i<164,six=i<164 and bool(m['six'][i]),
          group=int(group[i])if i<164 else -1,rows=int((ids==i).sum())))
    checks=[]
    for side,z in [('dev',train),('eval',~train)]:
        checks.append(dict(side=side,n=int(z.sum()),targets=int(z[:164].sum()),families=len(set(v['family']for v,b in zip(rows,z)if b)),
                      prompts=int(z[ids].sum()),six=int((m['six'][:164]&z[:164]).sum())))
    emit28(M31/'local/questions.json',docs)
    for l,p,key in [(12,0,'name12_W'),(34,3,'answer34_W')]:
        W=panel28(S29)[key];H=unit23(B17(fetch30(origin,l,p)).astype(float));U=W@H.T
        need(abs(U[:,:6932]-O['response'][:,:,int(l==34)]).max()<1.e-9 and
             abs(U[:,6932:]-(owner[6932:]==np.arange(164)[:,None])).max()<1.e-9,'order')
        log(key,2+int(l==34),3)
    archive20(M31,origin=origin,ids=ids,owner=owner,train=train,group=group,six=m['six'][:164])
    return dict(inputs=len(docs),subjects=len(rows),promptHash=digest(docs),maxName=max(v['pos'][0]-v['start']+1 for v in docs),
        tokenCount=sum(v['pos'][0]-v['start']+1 for v in docs),limit='Exposed data. Color labels only for reporting. Family split for transfer only, never for targeting.'),rows,checks
if __name__=='__main__':
    stage31(M31,material31,'Use identical 8208 P4530 inputs in order. Verify whole names and exact QR readouts and all physical boundaries on replay. Hash alternating target families and separately alternating families without targets. Identity comparisons use unseen historical names only, not current anchor self matches.')
