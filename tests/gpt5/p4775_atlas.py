"""Build a cross-referenced native atlas with both winners and failed routing cases."""
import p4775_stats as st
from p4775_stats import *
def writecsv(key,fields,rows):
    with (release/(key+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f);w.writerow(fields);w.writerows(rows)
def main():
    st.setup();release.mkdir(exist_ok=True);L=st.L;j=st.j
    W=st.W;m=st.m;ok=st.ok;change=st.change;b=st.buff
    source=[];responses=[];route=[];cases=[];structure=[];counts=[]
    results=read(R/'conclusion.json')
    for fam in ['country','rock']:
        for style in modes:
            i=a[(family==fam)&(mode==style)]
            o=results['results'][fam][style];cell=[fam,style,o['eligible']]
            im=i[music[i]];ix=i[choice[i]==0]
            # Role exchange with same spelling at the query is equivalent to flipping both role and pick.
            rel=ix//48*48+((ix%48)//24)*24+((ix%24+12)%24)+1 if style in ['literal','alias','plain']else ix//48*48+((ix%48)//24)*24+((ix%24+12)%24)
            assert all(rr[l]['cue']==rr[r]['cue'] for l,r in zip(ix,rel))
            assert (role[rel]!=role[ix]).all()and(order[rel]==order[ix]).all()
            # Exchange statements while leaving both roles and query fixed.
            alt=ix//48*48+(ix%48+24)%48
            for label,left,right in [('speaker',ix,rel),('statement',ix,alt),('select',ix,ix^1)]:
                dual=ok[left,0]&ok[right,0];different=(W[left,0]!=W[right,0])
                # paired 2x2 counted with pick=0 as reference. Speaker counts have both directions for position selectors.
                counts.append(cell+[label,len(left),int(dual.sum()),int(different.sum()),int((music[left]!=music[right]).sum())])
            # Direct layer projections on Gate and Up at original RMS scale. No knockout claim.
            T=b['trace'];delta=(T[im]-T[im^1]).mean(0)
            for k,p in enumerate(delta):source.append(cell+[(k-1)//2,'embedding' if k==0 else 'attn' if k%2 else 'mlp',*p])
            for k,op in enumerate(st.arms):
                if op not in o['arms']:continue
                e=o['arms'][op]
                for col,u in enumerate(anchor):
                    z=[s[im,k,col]for s in (b['gate'],b['up'],b['z'])]
                    t=[s[im^1,k,col]for s in (b['gate'],b['up'],b['z'])]
                    responses.append(cell+[op,u,e['both'],e['hits'],*e['loss'],*[x.mean()for x in z+t],*[float((x-y).mean())for x,y in zip(z,t)]])
            for l in ['21','28']:
                h,peer=L['heads'][l];P=b[l+'project']/b['preRMS'][:,None,:]
                mass=b[l+'mass'];G=mass[:,:,2]-mass[:,:,3]
                for head in range(32):
                    r=ci(G[:,head]*(1-2*choice),i)
                    vals=mass[i,head]
                    route.append(cell+[l,head,'target' if h==head else 'amplitude'if peer==head else 'observed',*r,
                        *vals.mean(0),*(P[im,head]-P[im^1,head]).mean(0)])
                Y=b[l+'branches']
                Q=b[l+'Q'];sel=(choice==0)
                # pre-O output changes, for a fixed final query vs changed cache or query
                for k,op in enumerate(['clean','q','k','v','kv','qkv','suffix','qSuffix','sceneOff','otherQ','wrongQ']):
                    if op!='clean'and l+op not in o['arms']:continue
                    dx=Y[:,k]-Y[:,0];gap=Y[a^1,0]-Y[:,0]
                    projection=(dx*gap).sum(1)
                    denom=(gap**2).sum(1)
                    structure.append(cell+[l,h,op,float(np.linalg.norm(Q[i]-Q[i^1],axis=1).mean()),
                        float(np.linalg.norm(dx[i],axis=1).mean()),float(projection[i].sum()/denom[i].sum()),float(np.sqrt(((dx[i]-gap[i])**2).sum()/denom[i].sum()))])
            for p in i:
                # Failure and support are both retained.
                cases.append([int(p+first),*cell,rr[p]['cue'],rr[p]['answer'],*[int(W[p,j(k)]) if k in o['arms']else '' for k in ['clean','state','cache','both','transfer','wrong','21cut','28cut','joint','restoreQ28','restore28']],float(m[p,0]),float(b['up'][p,0,0])])
    shared=['family','mode','eligible'];terms=[k+str(u) for k in ['gate','up']for u in anchor]
    writecsv('sources',shared+['block','branch']+terms,source)
    writecsv('cells',shared+['arm','unit','both192','hit384','marginLoss','lo','hi']+[q+k for q in ['music','non','diff']for k in ['Gate','Up','Z']],responses)
    writecsv('heads',shared+['block','head','role','massPreference','lo','hi','last','prompt','first','second','suffixOther','cue']+terms,route)
    writecsv('QKV',shared+['block','head','replacement','queryChange','headChange','projectedFraction','relativeError'],structure)
    writecsv('decisions',['row']+shared+['selector','answer','clean','state','cache','both','transfer','wrong','21cut','28cut','joint','restoreQ28','restore28','margin','up7212'],cases)
    writecsv('swaps',shared+['change','n','both','winnerChanges','targetChanges'],counts)
    parent=base/'p4774/llama.json'
    write(release/'llama.json',dict(schema='native-1.13',parent=dict(path='../p4774/llama.json',sha=sha(parent)),model=d['model'],run=run,
        blocks=L['heads'],units=anchor,position='final prompt colon',stage='first step',evidence={k:sha(R/k)for k in ['verified.json','seal.json','run2_seal.json','run2/lock.json','run2/done.json','cross/done.json','transfer_seal.json','cross_seal.json','cross_case_results.jsonl','cross_conclusion.json','conclusion.json','case_results.jsonl']},
        results=results['results'],transfer=read(R/'cross_conclusion.json')['results'],passed=results['passPath']))
if __name__=='__main__':main()
