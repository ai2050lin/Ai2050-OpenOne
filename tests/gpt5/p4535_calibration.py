"""Score frozen first-token, full-word and all-step uniqueness rules, no tuning."""
import p4524_base
from p4535_words import *
def calibration35(q,log):
    d=G35/'local';v=panel28(M34);dev=np.flatnonzero(v['dev']);r=readcsv16(M31)
    rows,obs,tok,sel,src,rates=layout35(q)
    seq=read(d/'tokens.json');need(rows==read(d/'questions.json'),'rows')
    first=winner15(obs,q);gold=v['gold'][dev];N=len(rows)
    uniq=obs[:,13]>obs[:,14];strict=uniq.copy()
    for g in range(1,1+len(book(G35)['sizes'])):
        a=np.load(d/f'g{g}.npz');ix=a['ids'];y=a['scores']
        strict[ix]&=y[:,13]>y[:,14]
    raw=[];expanded=[];examples=[];terms=Counter()
    for j,s in enumerate(seq):
        text,closed,w=word(s,tok)
        value=re.split('["”\r\n]|<\|',text,1)[0].strip().lower()
        terms[(value,closed)]+=1
        raw.append(w);expanded.append(inv.HUES.index('purple')if closed and value=='violet' else w)
        examples.append(dict(code=rows[j]['code'],name=rows[j]['name'],genus=r[dev[j//4]]['genus'],family=r[dev[j//4]]['family'],
            order=['NP','PN'][j%2],label=inv.HUES[gold[j//4]],first=tok.decode([s[0]]),mapped=int(first[j]),full=w,
            word=value,closed=closed,firstUnique=bool(uniq[j]),pathUnique=bool(strict[j]),tokens=' '.join(map(str,s))))
    raw=np.array(raw);expanded=np.array(expanded)
    firstGreedy=np.array([next((k for k,row in enumerate(q['design']['choices'])if s[0]in row),-1)for s in seq])
    methods=dict(first=first,greedy=firstGreedy,closed=raw,closedFirstUnique=np.where(uniq,raw,-1),
        closedUnique=np.where(strict,raw,-1),violetSensitivity=np.where(uniq,expanded,-1))
    need(np.all(first==np.where(uniq,firstGreedy,-1)),'tie handling')
    loc=np.full(len(v['dev']),-1,int);loc[dev]=np.arange(len(dev));summary=[];result={}
    for method,ans in methods.items():
        a=ans.reshape(-1,4);ok=(a==gold[:,None])
        good=ok.all(1);stable=(a==a[:,:1]).all(1)&(a[:,0]>=0)
        rec=dict(valid=int((a>=0).sum()),correct=int(ok.sum()),four=int(good.sum()),consistent=int(stable.sum()),
            diffAll=int((ans!=first).sum()),changedMapped=int(((ans!=first)&(first>=0)).sum()))
        for label in ['dev','devClean']:
            i,j=loc[v['pair'][v['scope_'+label]]].T;need(min(i.min(),j.min())>=0,'scope')
            passes=good[i]&good[j];dif=stable[i]&stable[j]&(a[i,0]!=a[j,0])
            rec[label]=dict(n=len(i),both=int(passes.sum()),diff=int(dif.sum()),genera=len(set(v['gen'][dev[i[passes]]])),
                families=len(set(v['family'][dev[i[passes]]])),distinctGenera=len(set(v['gen'][dev[i[dif]]])))
        result[method]=rec
        for h in range(4):
            summary.append(dict(method=method,held=['taxon','alias'][h//2],order=['NP','PN'][h%2],n=len(dev),
                               valid=int((a[:,h]>=0).sum()),correct=int(ok[:,h].sum()),firstDiff=int((a[:,h]!=first[h::4]).sum())))
    need(result['first']['dev']['both']==3 and result['first']['devClean']['both']==1,'reference')
    proxy={k:bool(v0['diffAll']/N<=.01 and abs(v0['four']-result['first']['four'])/len(dev)<.01)for k,v0 in result.items()}
    log('words',N,N)
    return dict(n=N,results=result,proxy=proxy,tiedFirst=int((~uniq).sum()),tiedAny=int((~strict).sum()),
        terms=[[k,bool(c),z]for (k,c),z in terms.most_common()],
        limit='Mismatch includes invalid sentinel. Primary first vs closed (all greedy) and unique path sensitivity. Violet->purple exploratory folding only, never a new reference. Repeated pair successes share plants.'),examples,summary
if __name__=='__main__':stage35(C35,calibration35,dict(primary=WORD35['gate'],controls='Separate raw greedy, ties at first and any step. Optional violet sensitivity after observing v prefix, not for gate.'),[G35],['p4535_words.py','p4464_score.py','p4464_cuda.py'])
