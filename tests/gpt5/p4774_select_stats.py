"""Fixed-bag supplement scores. Every cell keeps both orders; i=music query."""
import p4774_stats as st
from p4774_stats import *
def main():
    F=read(M/'lock.json');arms=F['arms'];j=arms.index
    d=read(R/'select_input.json');v=d['rows'];root=R/'select'
    fs=[np.load(root/f'part{h}.npz')for h in [256,640,1024]]
    assert (root/'done.json').exists()and all(not len(p['changed'])for p in fs)
    def join(k):return np.concatenate([p[k]for p in fs],axis=int(k in ['up','gate','z']))
    w=join('ids')[:,:,0];ok=w==tok[[words.index(r['answer'])for r in v],None];sw=w!=w[:,:1]
    idx=np.arange(len(v));f,pick,ss,pos,order=[np.array([r[k]for r in v])for k in ['family','selected','semantic','location','order']]
    st.cluster=np.array([r['slot']for r in v]);loc=units.index(7212)
    q=join('option');m=q[:,:,2]-q[idx,:,3+(f=='rock').astype(int)]
    st.err=abs(m-m[:,:1]);st.sw=sw;st.j=j
    y={k:join(k)[:,:,loc]for k in ['up','gate','z']}
    out={}
    for focus in ['country','rock']:
        o=out[focus]={}
        for h in range(3):
            i=idx[(f==focus)&(ss==1)&(pos==h)]
            assert all(ss[i^1]==0)
            pair=ok[i]&ok[i^1];ab=pair.reshape(-1,2,len(arms)).all(1)
            c=o[str(h)]={'n':len(i),'eligible':bool(pair[:,0].mean()>.5),'responses':{},'scores':{}}
            for t,a in y.items():
                gap=a-a[:,idx^1];c['responses'][t]={k:ci(gap[j(k)],i)for k in arms[:11]}
                c[t+'weakening']={k:ci(gap[j(k)]-gap[0],i)for k in ['cut','peer','scene','tag','menu','rest','old','all']}
                c[t+'vsPeer']=ci(gap[2]-gap[3],i)
                c[t+'byOrder']=[ci(gap[0],i[order[i]==n])for n in [0,1]]
            ii=np.r_[i,i^1]
            for k,n in enumerate(arms):
                c['scores'][n]=dict(both=int(pair[:,k].sum()),four=int(ab[:,k].sum()),music=int(ok[i,k].sum()),other=int(ok[i^1,k].sum()),
                   flips=int(sw[ii,k].sum()),mae=float(st.err[ii,k].mean()))
            c['rescue']={t:resc(ii,t)for t in ['cut','old','all']}
            print(focus,h,c['scores']['clean'],np.round(c['responses']['up']['clean'],4),np.round(c['upweakening']['tag'],4))
        for role in [0,1]:
            i=idx[(f==focus)&(pos==0)&(ss==role)]
            o['move'+str(role)]={}
            for h in [1,2]:
                x=np.zeros(len(v));x[i]=y['up'][0,i+h*4]-y['up'][0,i];o['move'+str(role)][str(h)]=ci(x,i)
    with (R/'select_case_results.jsonl').open('w',encoding='utf8')as file:
        for h,r in enumerate(v):
            file.write(json.dumps(dict(**r,run=run+'/select',ids=d['seq'][h],file='select/part'+str(256+(h//384)*384)+'.npz',index=h%384,
                winners=w[h].tolist(),correct=ok[h].tolist(),margin=m[h].tolist()),allow_nan=False)+'\n')
    write(R/'select_conclusion.json',out)
if __name__=='__main__':main()
