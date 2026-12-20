"""Size, precision and scope of the part-dependent effect versus actual value replacement."""
from p4499_base import *
import p4499_field as cap,p4499_route as route,p4499_causal as ca
ROOT=BASE/'scale';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='0fe0b41b8e6ee90dd1f9a60a68c638c9b15d3093e08213b0927ae430d1e8097b'
def prior():ca.prior();checkmod(ca,PAR)
def design():
    return plan99(__file__,'scale','查询效应与换 V 整体效应的比例、精度和首位变化',
     '等幅实验的查询优势局限于交换读取权重引起的较小增量，不能解释完整的花果响应。',
     '冻结实际干预，比较换 V 与改用异部位读取引起的增量。按科核对首位、接收端导数和数值精度，分开误差与效应。',
     'Exposed. Native and float tail. Let F=natural minus own, B=natural minus opposite, '
     'S=F-B. X=Q Shapley within S, Y=outside rest. Energy ||S||^2/||F||^2, R for B predicting F, '
     'signed projection onto F; same for X. Single and genus-part interaction. Small only if upper '
     'energy <.50 and R(B) lower>.50 both frames, otherwise retain actual size. Compare exact V '
     'replacement to own recomputation, centered 10, and 11-candidate top changes. Assess true '
     'local J on applied BF16 pins vs nominal, S at native and float tail; criterion R>.10 and '
     'gain>=.05 lower>0 vs roll. Disagreement by 21 baseline correct subset, no accuracy claim. '
     'Record single amaranth pair. Family bootstrap 4000 seed4475 CPU900s 72MiB.',
     dict(parent=PAR),['p4499_field.py','p4499_route.py','p4499_causal.py'])
def run(q,s):save99(D,q,PAR)
def metrics(y,v,f):
    x=flat(y);z=flat(v);den=(x*x).sum(1)
    p=ratio((x*z).sum(1),den,f);e=ratio((z*z).sum(1),den,f)
    b0=fitstat(y,y-v,np.zeros_like(y),f)['R']
    return dict(proj=p,energy=e,omit=b0,small=bool(e[2]<.5 and b0[1]>.5))
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    z=ca.load0();idx=ca.idx;rep={};out=[];tab=[];f=fam(q)
    applied=np.concatenate([f64(np.load(ca.D/f'pin{l}.npy')) for l in HEAD],axis=2)
    nominal=np.concatenate([np.load(ca.D/f'd{l}.npy').astype(float) for l in HEAD],axis=2)
    J=ft.fixedJ()
    P=applied[:,idx('opposite')]-applied[:,idx('own')]
    G=J(P);H=J(nominal[0]-nominal[1]);R=J(np.roll(P,1,axis=1))
    top=z['native'][:,:,:11].argmax(-1)
    known=np.asarray([v['correct'] for v in lines(identity97.D)]).reshape(2,85,4).all((0,2))
    need(known.sum()==21,'subset')
    def truth(k):return top[:,idx(k)]
    for j,fr in enumerate(FRAMES):
        block=rep[fr]={}
        for key,k in [('base','own'),('v','own'),('own','opposite'),('own','q'),('own','k'),('own','removeQ'),('own','removeK')]:
            change=one99(truth(key)!=truth(k),j).reshape(85,8)
            block[key+'_'+k]=dict(n=int(change.sum()),genera=int(change.any(1).sum()),known=int(change[known].sum()),
                                rate=ratio(change.sum(1),np.full(85,8.),f))
    for i,mode in enumerate(['native','tail32']):
        vals=ten(center(z[mode]))
        def arm(k):return vals[:,idx(k)]
        F=arm('base')-arm('own');S=arm('opposite')-arm('own')
        X=(S+arm('q')-arm('k'))*.5
        if not i:
            for j,u in enumerate(testrows(q)):
                def norm(v):return float(np.linalg.norm(v[j]))
                tab.append(dict(case=u['case_id'],noun=u['noun'],F=norm(F),S=norm(S),query=norm(X),outside=norm(S-X),
                       swapped=bool(truth('own')[j]!=truth('opposite')[j]),baseChange=bool(truth('base')[j]!=truth('own')[j])))
        for j,fr in enumerate(FRAMES):
            for label,fn in [('single',lambda x:x),('double',dbl)]:
                def sel(x):return fn(one99(x,j))
                y=sel(F);t=sel(S)
                name=mode+'_'+fr+'_'+label;g=rep[name]={}
                for k,x in [('swap',S),('query',X),('outside',S-X),('nominalError',arm('v')-arm('own'))]:
                    m=g[k]=metrics(y,sel(x),f)
                    out.append(dict(target=name,term=k,energy=m['energy'][0],low=m['energy'][1],high=m['energy'][2],
                        projection=m['proj'][0],omitR=m['omit'][0],small=m['small']))
                g['queryOnSwap']=metrics(t,sel(X),f)
                g['applied']=fitstat(t,sel(G),sel(R),f)
                g['nominal']=fitstat(t,sel(H),sel(R),f)
                g['close']=metrics(t,sel(arm('v')-arm('own')),f)
                g['tailError']=metrics(t,sel(S-(ten(center(z['tail32']))[:,idx('opposite')]-ten(center(z['tail32']))[:,idx('own')])),f)
        log(mode,i+1,2)
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
