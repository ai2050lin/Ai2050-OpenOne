from p4623_score import *
import csv
def main():
    check_write(V,1<<22)
    v=panel()
    f=np.load(checked23('predict1')/'forecast.npz')
    a=np.load(checked23('core1')/'out.npz')
    b=np.load(V/'actual.npz')
    correct=a['names'][:,:,4:8,0]>a['names'][:,:,4:8,1]
    elig=(a['base'][:,0,12:20,:11].argmax(-1)==np.array([r['gold']for r in v])[:,None]).all(-1)
    good=correct[:,1].all(1)
    raw=a['edits'][...,:8,:11].argmax(-1)
    with (V/'pairs.csv').open('w',encoding='utf-8-sig',newline='')as handle:
        w=csv.writer(handle)
        w.writerow(['id','family','same_genus','latinA','latinB','commonA','commonB','old','target','eligible','method','condition','namesCorrect','question','S5','R5','S13','R13','S','R','improvesBoth','AtoA','AtoB','BtoA','BtoB','gainA','gainB'])
        for z,m,k in np.ndindex(len(v),2,4):
            p=v[z]
            pred=srpair(f['pred'][:,z,m,k]).flatten()
            for q,key in enumerate(['q13','q14']):
                val=b[key][z,m,k];role=b[key+'_gain'][z,m,k]
                box=raw[z,m,k,:,4*q+2:4*q+4].flatten()
                w.writerow([z,p['family'],p['same'],*p['names'],p['gold'],p['target'],int(elig[z]),methods[m],states[k],sum(correct[z,[0,1,2,1][k]]),key,*pred,*val,int(val[0]>abs(val[1])),*box,role[0,2]-role[0,3],role[1,3]-role[1,2]])
    tag={}
    for key,sel in [('all',np.ones(len(v),bool)),('eligible',elig),('nameOK',good),('both',good&elig),('same',np.array([r['same']for r in v]))]:
        u=tag[key]=dict(n=count(sel))
        for i,m in enumerate(methods):
            for j,k in enumerate(states):
                change=b['q14'][sel,i,j]
                y=raw[sel,i,j,:,4:]==1
                gain=b['q14_gain'][sel,i,j]
                effect=np.stack([gain[:,0,2]-gain[:,0,3],gain[:,1,3]-gain[:,1,2]],1)
                x=change[:,0]>abs(change[:,1])
                real=np.stack([y[:,0,2],y[:,1,3]],1)
                wrong=np.stack([y[:,0,3],y[:,1,2]],1)
                u[m+'_'+k]=dict(n=count(x),real=count(real),wrong=count(wrong),both=count((real&~wrong).all(1)),joint=count(x&(real&~wrong).all(1)),
                    absolute=count((effect>0).all(1)),minimum=ci23(effect.min(1)) if len(effect) else None)
    print({k:r['n']for k,r in tag.items()})
    write(V/'subsets.json',tag)
if __name__=='__main__':main()
