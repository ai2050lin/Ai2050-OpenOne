"""Descriptive joint support, actual transitions, route decomposition and cross-phase overlap."""
import p4772_stats as st
import sys
st.setup(*sys.argv[1:])
from p4772_stats import *
def main():
    summary={}
    for f in sorted(set(frame)-{'category'}):
        e=summary[f]={}
        i=idx[(frame==f)&(dom!='transport')&(side==0)]
        e['n']=len(i);e['both']=int((ok[i,0]&ok[i+1,0]).sum())
        e['scores']={}
        for k,n in enumerate(arms):
            both=ok[i,k]&ok[i+1,k];nat=ok[i,0]&ok[i+1,0]
            e['scores'][n]=dict(repeat=int(ok[i,k].sum()),classify=int(ok[i+1,k].sum()),both=int(both.sum()),lost=int((nat&~both).sum()),saved=int((~nat&both).sum()),
                flips=sum(int((win[h,k]!=win[h,0]).sum())for h in [i,i+1]))
        e['head']={}
        for b,h,peer in lock['heads']:
            mass=a['mass'+str(b)][:,h];proj=a['p'+str(b)][:,h]/a['preRMS'][:,None]
            e['head'][str(b)]=dict(massTerm=mass[i].mean(0).tolist(),massTopic=mass[i+1].mean(0).tolist(),
                projDiff=(proj[i]-proj[i+1]).mean(0).tolist())
        e['signedOpposition']=int(((d[np.r_[i,i+1],j('pos')]>0)&(d[np.r_[i,i+1],j('u11873')]<0)).sum())
        all4=ok[np.array([i[query[i]==0]+h for h in range(4)]),0].all(0)
        e['allFour']=int(all4.sum());e['fourDenom']=len(all4)
        e['crossed']=int(ok[i[query[i]==1],0].sum()+ok[i[query[i]==0]+1,0].sum())
        e['taskByKey']={}
        for t in types[:3]:
            q=idx[(dom==t)&(frame==f)&(side==0)]
            e['taskByKey'][t]={str(h):contrast(q[query[q]==h],1,0)for h in [0,1]}
        if stem:
            e['singleSigned']=int(((d[np.r_[i,i+1],j('singlePos')]>0)&(d[np.r_[i,i+1],j('u11873')]<0)).sum())
    prior={x['text']:x for x in map(json.loads,(prior71/'case_results.jsonl').open(encoding='utf8'))}
    prev=[(i,prior[r['text']])for i,r in enumerate(rr)if r['text']in prior]
    summary['overlap']=dict(n=sum(x['text']in prior for x in rows),held=len(prev),sameTop=sum(int(win[i,0]==p['top'][0])for i,p in prev))
    write(R/(stem+'decision.json'),summary)
    for f,e in summary.items():
        if f=='overlap':print(e);continue
        print(f,e['n'],e['both'],e['allFour'],e['fourDenom'],e['signedOpposition'],e.get('singleSigned'))
        for k in ['clean','pos','u11873','pair','pairExtra','backPos','backPair','joint','joint_pos','joint_neg','joint_pair','singlePos','singleOpposed']:
            if k in e['scores']:print(k,*e['scores'][k].values())
if __name__=='__main__':main()
