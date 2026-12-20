"""Cross-name address checks for natural and V-mediated B25 states."""
from p4503_base import *
import p4503_split as sp,p4503_select as sel,p4501_identity as ident
ROOT=BASE/'address';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='f5119cfc0c78af8e7226d0507f08118ba4c6ca03a27314f6e00878f584b67ae0'
SUB='a7f81096c618e948f33fb834f2540fe09d05b2cee01ce94c2e0a76c11fa37f9b'
def prior():prior03();checkmod(sp,PAR);checkmod(sel,SUB)
def design():
    return plan03(__file__,'address','B25 值变化是否能区分同色近邻的异名',
       '若 B25 的值变化携带可定位的物种身份，花果差应允许学名和俗名互找，且比早期名称与自然响应更可靠。',
       '复用 split 的四个 B25 头输出。先取花果差，与直接对花果两次观察的均值分开。沿用 P4501 同属双向与全库严格互选。无新前向。',
       'Primary = late V displacement flower minus fruit, pre-O all heads. Need both frames raw win>=.65, '
       'gain>=.05 lower>0 over P4501 mlp, embed and B25 natural difference, >=43 genera perfect on both frames '
       'and >=43 perfect in 170 gallery. Also report development G6 and H32, earlier and average views as '
       'descriptive. No address constructed from target answers. Same 4000 family draws seed4475. CPU900s 72MiB.',
       dict(parent=PAR,development=SUB),['p4503_split.py','p4503_interaction.py','p4503_engine.py','p4503_select.py'])
def features(q):
    h=f64(np.load(sp.D/'h25.npy'))
    a=h[:,1]-h[:,0];v=h[:,3]-h[:,2]
    for k,x in [('natural',h[:,0]),('background',h[:,2]),('soloV',a),('lateV',v),('conditional',v-a),
                ('g6',v[:,3840:4480]),('q32',v[:,4096:4224])]:
        y=x.reshape(170,2,4,-1)
        for tag,r in [('difference',y[:,0]-y[:,1]),('mean',(y[:,0]+y[:,1])*.5)]:
            yield k+'_'+tag,r.reshape(680,-1)
@threadpool_limits.wrap(limits=3)
def run(q,s):
    save99(D,q,PAR);z={}
    for name,x in features(q):
        a=normframe(x,q).reshape(2,170,2,-1)
        z[name]=a[:,:,0]@a[:,:,1].transpose(0,2,1)
    np.savez(D/'cosine.npz',**z)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    z=dict(np.load(D/'cosine.npz'));old=np.load(ident.D/'cosine.npz')
    z.update({k:old[k] for k in ['mlp','embed']})
    y={k:ident.judge(v) for k,v in z.items()}
    ref=['mlp','embed','natural_difference'];rep={};tab=[];out=[]
    for k,u in y.items():
        a=rep[k]=dict(strict=int(u['strict'].sum()),full=int(u['full'].sum()),possible=int((u['gap']>0).all(0).sum()))
        for j,fr in enumerate(FRAMES):
            a[fr]=dict(win=cluster(q,u['win'][j]),gain={c:cluster(q,u['win'][j]-y[c]['win'][j]) for c in ref})
        a['passed']=bool(a['strict']>=43 and a['full']>=43 and all(a[fr]['win'][0]>=.65 and
          all(g[0]>=.05 and g[1]>0 for g in a[fr]['gain'].values()) for fr in FRAMES))
        out.append(dict(method=k,strict=a['strict'],full=a['full'],possible=a['possible'],card=a['card']['win'][0],profile=a['profile']['win'][0]))
        for g in range(85):
            tab.append(dict(case=k+'_'+str(g),genus=testrows(q)[g*8]['genus'],strict=bool(u['strict'][g]),full=bool(u['full'][g]),
              card=float(u['gap'][0,g]),profile=float(u['gap'][1,g])))
    if first:cpu_log(D)('done',1,1)
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
