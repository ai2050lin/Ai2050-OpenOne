"""Factorial contrasts and examples, descriptive only."""
from p4595_score import *
def detail():
    rows,cc,a,b0,k,f,fr,z,p=read()
    ii=np.flatnonzero((fr==1)&(k=='color'))
    Y=center(z['y40']);T=Y.argmax(-1);n=len(k)//2
    y=Y[ii]
    w=Family(f[ii])
    phase={}
    for l in (26,32,40):
        r=center(z['y'+str(l)][ii])
        Q=(r[:,0]+r[:,1]-r[:,2]-r[:,3])/4
        M=(r[:,0]-r[:,1]+r[:,2]-r[:,3])/4
        I=inter(r)/4
        pw=mse(r[:,:4]-r[:,:4].mean(1,keepdims=True))
        need(abs(pw-mse(Q)-mse(M)-mse(I)).max()<1.e-9,'power')
        phase[str(l)]=dict(power=w.avg(pw),share=[w.compare(pw-mse(v),pw)['gain']for v in [Q,M,I]])
    tab=[];best=[]
    for i in ii:
        x,r=rows[a[i]],rows[b0[i]];s,t=int(T[i,0]),int(T[i,3])
        stable=bool(s!=t and s==T[i-n,0]and t==T[i-n,3])
        valid=bool(stable and (s,t)==(x['gold'],r['gold']))
        vals=Y[i,:,s]-Y[i,:,t]
        q=p['H4_40'][i,:,s]-p['H4_40'][i,:,t]
        record=dict(index=int(i),family=x['family'],a=x['text'].split('\n')[2],b=r['text'].split('\n')[2],form=x['form'],sameGenus=x['genus']==r['genus'],stable=stable,valid=valid,
             top=[HUES[j] for j in T[i]],aMinusB=vals.tolist(),H4=q.tolist(),mixedI=float(vals[0]+vals[3]-vals[1]-vals[2]))
        tab.append(record)
        if valid:best.append(record)
    save(D/'examples.json',dict(ledger=phase,cases=tab))
    print('ledger',phase)
    print('facts',len(best),'stable genus',sum(x['sameGenus']and x['stable']for x in tab))
    for r in best[:2]:print(r)
if __name__=='__main__':detail()
