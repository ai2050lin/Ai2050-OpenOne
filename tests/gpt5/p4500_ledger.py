"""Vector residual and squared loss decomposition in both correction orders and 24 permutations."""
from p4500_base import *
ROOT=BASE/'ledger';D=ROOT/'local';PF=ROOT/'preflight.json'
def prior():prior00()
def design():
    return plan00(__file__,'ledger','分解原生颜色误差，内容与接收端谁先限制同属花果双差',
      '有符号误差和损失减少量两种分解、两种次序和精度下，J 或 D 中的同一项始终占主导。',
      '固定 P4499 的预测和 P4491 的实测换 V，先校正 J 或先校正 D。再将传入分解为值、名内分配、总量，与 J 做四因子全排列。',
      'Prior data only. F=base minus actual V replacement, ten centered, BF16 native and FP32 tail. '
      'Check all 16 corners, signed projection of three error vectors and all cross terms on total '
      'squared error. Conditional correction of D/J in both orders. Also Shapley of vector change and '
      'squared loss reduction among J,V,w,m. Compare on same material across both frames, raw per query, '
      'species, species x part and individual name type. Primary dominance: same D or J exceeds .50 '
      'lower>.50 of signed error in both orders and positive loss gain both orders on each double '
      'contrast and precision. No causal assignment from this algebra. Family 4000 seed4475. CPU900s 72MiB.',
      dict(corners=16))
def run(q,s):save99(D,q,REF00)
def corners(q):
    J,H,d,g,y,fp,diag=raw00(q)
    ix=panel(q)[0];n=tk.inputs(q)[0]
    v=np.zeros((680,10,256));v[np.arange(10)<n[:,None]]=np.load(tk.D/'token.npz')['product']
    hs=[]
    for i,l in enumerate(HEAD):
        _,_,V,T,*_=[u[DEV:] for u in packet(l,q)]
        W,M=diag[l]['truth'];w,m=diag[l]['main']
        z=v[ix,:,128*i:128*(i+1)]
        output=[]
        for k in range(8):
            a=(M if k&4 else m)[:,None]*(W if k&2 else w)
            output.append(np.einsum('ij,ijk->ik',a,(V if k&1 else z)-T))
        hs.append(np.stack(output))
    ds=np.concatenate(hs,2)
    need(np.allclose(ds[0],g,atol=1e-8) and np.allclose(ds[7],d,atol=1e-8),'D')
    return dict(native=y,tail=fp),np.stack([act(J if k&8 else H,ds[k%8]) for k in range(16)])
def compute(target,p,f):
    err=target-p[0];den=dot00(err,err)
    def proj(x):return ratio(dot00(x,err),den,f)
    def gain(a,b):
        ea=target-p[a];eb=target-p[b]
        return ratio(dot00(ea,ea)-dot00(eb,eb),den,f)
    result={}
    for tag,mid in [('firstD',7),('firstJ',8)]:
        terms=dict(residual=target-p[15],D=p[7]-p[0] if mid==7 else p[15]-p[8],J=p[8]-p[0] if mid==8 else p[15]-p[7])
        need(np.allclose(sum(terms.values()),err,atol=1e-10),'sum')
        r=result[tag]={}
        for k,x in terms.items():
            r[k]=dict(proj=proj(x),energy=ratio(dot00(x,x),den,f))
        r['D']['gain']=gain(0,7) if mid==7 else gain(8,15)
        r['J']['gain']=gain(0,8) if mid==8 else gain(7,15)
        for a,b in [('D','J'),('residual','D'),('residual','J')]:
            r[a+'_'+b]=ratio(2*dot00(terms[a],terms[b]),den,f)
    num=np.zeros((4,85));loss=np.zeros_like(num)
    for order in permutations(range(4)):
        a=0
        for i in order:
            b=a|(1<<i)
            num[i]+=dot00(p[b]-p[a],err)/24
            loss[i]+=dot00(2*target-p[b]-p[a],p[b]-p[a])/24
            a=b
    need(np.allclose(num.sum(0),dot00(p[15]-p[0],err)) and np.allclose(loss.sum(0),den-dot00(target-p[15],target-p[15])),'permutations')
    result['four']={k:dict(proj=ratio(num[i],den,f),gain=ratio(loss[i],den,f)) for i,k in enumerate(['V','w','m','J'])}
    result['R']={str(k):fitstat(target,v,np.zeros_like(target),f)['R'] for k,v in enumerate(p)}
    result['dominant']={k:bool(all(result[t][k]['proj'][1]>.5 and result[t][k]['gain'][1]>0 for t in ['firstD','firstJ'])) for k in ['D','J']}
    return result
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    targets,p=corners(q);tab=[];z={};out=[]
    for i,(mode,y) in enumerate(targets.items()):
        for label,fn in metrics00():
            for typ in ['both','taxon','common'] if label.endswith('double') else ['both']:
                def transform(x):
                    v=fn(x)
                    return v if typ=='both' else v[:,int(typ=='common')]
                target=transform(y);pred=[transform(v) for v in p]
                tag=mode+'_'+label+'_'+typ
                r=z[tag]=compute(target,pred,fam(q))
                if mode=='native' and typ=='both' and not label.endswith('question'):
                    ref=read(chain.D/'conclusion.json')['color_'+label]['main']['R'][0]
                    need(abs(r['R']['0'][0]-ref)<1.e-8,'old')
                tab.extend(rows00(q,tag,target,{str(i):v for i,v in enumerate(pred)},list(map(str,range(16)))))
                for method in ['firstD','firstJ','four']:
                    for k,v in r[method].items():
                        if not isinstance(v,dict):continue
                        out.append(dict(target=tag,order=method,term=k,proj=v['proj'][0],low=v['proj'][1],high=v['proj'][2],
                                        gain=v.get('gain',[None])[0],energy=v.get('energy',[None])[0]))
        log(mode,i+1,2)
    return z,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
