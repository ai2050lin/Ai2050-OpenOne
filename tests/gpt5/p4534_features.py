"""Visible-view kernels on all 5120 coordinates. Do not join counterpart name."""
import p4524_base
from p4534_base import *
KEY34=['letters','embed','h12','h20','last28','last34','heads','z33']
def feature34(q,log):
    m=panel28(M34);u=m['U'];tr=np.flatnonzero(m['eligible']);n=len(u)
    docs=docs31();cut=panel28(M32)['offsets'];src=sites31()['origin'];pan={};rows=[];cases=[]
    def add(name,K):
        for h,A in enumerate(K):
            err=float(abs(A[tr]-A[tr].T).max())
            need(A.shape==(n,len(tr)) and np.isfinite(A).all() and err<1.e-8 and abs(A[tr].diagonal()-1.).max()<1e-8,'gram')
            rows.append(dict(view=h,name=name,train=len(tr),subjects=n,mean=float(A.mean()),symmetry=err))
        pan[name]=np.stack(K)
        log(name,len(pan),len(KEY34))
    def kernel(name,X):
        L=[]
        for h in range(2):
            x=unit23(X[u[:,h]].astype(float)).reshape(n,-1)/np.sqrt(2)
            L.append(x@x[tr].T)
        add(name,L)
    letters=[]
    for h in range(2):
        names=[str(w).lower()for w in m['names'][:,h]]
        ts=[docs[j]['ids'][docs[j]['start']:docs[j]['pos'][0]+1]for j in u[:,h,0]]
        A=np.zeros((n,len(tr)))
        for V in [[grams24(w)for w in names],ts,[[w.split()[0]]for w in names],[[w.split()[-1]]for w in names],[[w[-3:]]for w in names]]:
            A+=binary24(V,[V[t]for t in tr])
        for v in [names,ts]:
            t=np.array([len(w)for w in v]);A+=np.minimum(t[:,None],t[tr])/np.maximum(t[:,None],t[tr])
        letters.append(A/7)
        cases.append(dict(view=h,meanLetters=float(np.mean(list(map(len,names)))),meanTokens=float(np.mean(list(map(len,ts))))))
    add('letters',letters)
    for l in (0,12,20):kernel('embed'if not l else 'h'+str(l),means31(l,cut))
    for l in (28,34):kernel('last'+str(l),B17(fetch30(src,l,3)))
    kernel('heads',np.hstack([B17(arr31('b28_head')[:,768:896]),B17(arr31('b30_head')[:,640:768])]))
    kernel('z33',B17(arr31('b33_z')))
    archive20(K34,**pan)
    return dict(keys=KEY34,limit='Single name, average of two same-order cosine kernels. Letters = equal weights char 2/3grams, token set, first/last word, suffix, character and token length. Terminal heads B28/H6 and B30/H5. A label-free predictor may read both orders of the visible name.'),cases,rows
if __name__=='__main__':stage34(K34,feature34,'Cosines using visible name only, both orders. All columns are eligible development subjects. Equal weight over eight when pooled.',[M34],['p4531_native.py','p4530_base.py'])
