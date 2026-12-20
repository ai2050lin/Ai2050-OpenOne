"""Evaluate the actual native components with the same support and no refitting."""
import p4524_base
from p4531_static import *
from p4531_recover import *
def means31(l,cut):
    a=arr31(f'span{l}');z=np.empty((len(cut)-1,5120),float)
    for j in range(0,len(z),256):
        u=cut[j:j+257]
        x=B17(a[u[0]:u[-1]]).astype(float)
        z[j:j+256]=np.add.reduceat(x,u[:-1]-u[0],axis=0)/np.diff(u)[:,None]
    return z
def native31(q,log):
    need(raw31()==book(N31)['receipt'],'recovery')
    m=sites31();docs=docs31();cut=offsets31(docs)
    pan={};n=0;logs=[]
    def add(k,x):
        nonlocal n
        pan[k]=max31(dot31(x,m))
        n+=1;log(k,n,16)
    for l in STATES31:
        x=means31(l,cut)
        if l==0:need(np.array_equal(x[::2],x[1::2]),'embeddings')
        add('span'+str(l),x);del x
    for l in GATES31:
        for k in ['gate','up','z']:
            z=B17(arr31(f'b{l}_{k}')).astype(float)
            if k=='gate':
                add('pre'+str(l),z)
                z=z/(1.+np.exp(-z))
            add(k+str(l),z)
            del z
    a=B17(arr31('b28_head')).astype(float)
    b=B17(arr31('b30_head')).astype(float)
    def pair(i,j):
        return np.hstack([a[:,128*i:128*(i+1)],b[:,128*j:128*(j+1)]])
    add('twoHeads',pair(6,5))
    add('shiftHeads',pair(7,6))
    add('allHeads',np.hstack([a,b]))
    del a,b
    need(n==14 and all(np.isfinite(x).all() and abs(x).max()<=1.000001 for x in pan.values()),'numeric')
    cases,rows=summarize31(pan,m,log);log('scores',15,16);archive20(H31,**pan)
    log('stored',16,16)
    return dict(limit='Mean over full name span, no per-name parameter. Gate is SiLU evaluated in FP64 from native preactivation. z is actual BF16 down input. Evaluated on the same prompts, no causal intervention.'),cases,rows
if __name__=='__main__':
    stage31(H31,native31,RULE31+' Compare 3 full token means h0,12,20, gated products B33 and B20 vs SiLU(g),preactivation,up, B28 H6 + B30 H5 vs shifted pair and concatenated all 80 heads. No new directions tuned. Read at last prompt token only except name spans. Single fixed competition rule.',[M31,N31,S31],['p4531_static.py','p4531_capture.py'])
