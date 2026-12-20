"""Measure within-genus alignment and distinguish a wrong pairing from a one-name preference."""
from p4501_base import *
import p4501_field as field
ROOT=BASE/'identity';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='f9f7c5d10ba926f98321041790d7644cd1aed30a124103d708231802c56973c1'
def prior():prior01();checkmod(field,PAR)
def design():
    return plan01(__file__,'identity','同色近邻跨名失败来自单名偏好还是两两配对整体颠倒',
      'B12 到 B23 前的前馈增量保留可跨名的物种差。若错配主要来自单个名字受偏爱，消掉行列偏置可恢复严格互认。',
      '全维名称增量和投到两头后的向量分别测。固定所有对名余弦再减全池各行列前十均值。按四格配对和不可变的条件划分错配。',
      'Exposed. Use complete name-token mean state or mean changes across sublayers. Normalize and center '
      'by same frame/register outside family, no counterpart used in salience. Two-way cosine vs CSLS k=10 '
      'over all 170. Primary MLP sum B12..22, compared with attention, n12, n23, B11 product and word '
      'embedding, and separate native V. Require true opposite-name win >=.65 per frame and gain>=.05 '
      'lower>0 over each, strict all eight >=.50 of 85, both members all 170 reciprocal >=.50. '
      'For csls correction also require .05 gain lower>0 over same raw score. For every group prove '
      'that additive row/column correction cannot fix a nonpositive two-by-two assignment gap. '
      'Layer scans descriptive only. 4000 draws seed4475 conditional gallery. CPU900s 72MiB.',
      dict(field=PAR,neighbors=10),['p4501_field.py'])
def features(q,log):
    keep,ix,si,t,n=geom01(q);n=n[DEV//2:]
    ref=np.load(tk.sg.D/'products.npy')
    yield 'product',pool98(f64(ref),n)
    yield 'embed',bank98(q)[0]['embed']
    actual=tk.inputs(q)[3]
    yield 'lateV',pool98(actual,n)
    def raw(k):return f64(field.state(k)[1048:])
    def mean(x):return pool98(x,n)
    def project(x):return mean(np.hstack([ac.direct(x,l,'V') for l in HEAD]))
    x=raw(0);g=np.zeros_like(x);p=np.zeros_like(x)
    for j in range(30):
        if j in [8,12,19,23,28]:yield 'hs'+str(j),mean(x)
        if j==12:
            start=x
            yield 'direct12',project(x)
        if j==23:
            yield 'att',mean(g)
            yield 'mlp',mean(p)
            yield 'direct23',project(x)
            yield 'attOnly',mean(start+g)
            yield 'mlpOnly',mean(start+p)
            yield 'Vatt',project(start+g)-project(start)
            yield 'Vmlp',project(start+p)-project(start)
            need(np.allclose(start+p+g,x,atol=1.e-7),'grid')
        a=raw(2*j+1);b0=raw(2*j+2)
        yield 'A'+str(j),mean(a-x)
        yield 'M'+str(j),mean(b0-a)
        if 12<=j<23:g+=a-x;p+=b0-a
        x=b0
        if j%5==4:log('B'+str(j),j+1,30)
def adjust(m):
    def top(x):return np.partition(x,-10,axis=-1)[...,-10:].mean(-1)
    return 2*m-top(m)[:,:,None]-top(m.transpose(0,2,1))[:,None,:]
@threadpool_limits.wrap(limits=4)
def run(q,s):
    save99(D,q,PAR)
    scores={}
    for tag,x in features(q,cpu_log(D)):
        v=normframe(x,q).reshape(2,170,2,-1)
        scores[tag]=v[:,:,0]@v[:,:,1].transpose(0,2,1)
    np.savez(D/'cosine.npz',**scores)
def judge(m):
    i=np.arange(170)
    true=m[:,i,i]
    a=true-m[:,i,i^1];b0=true-m[:,i^1,i]
    gap=a[:,::2]+a[:,1::2]
    need(np.allclose(gap,b0[:,::2]+b0[:,1::2]),'transpose')
    margins=np.stack([a,b0],2).reshape(2,85,2,2)
    bias=.5*np.abs(margins[:,:,0]-margins[:,:,1])
    perfect=(margins>1.e-12).all((2,3))
    need(np.array_equal(perfect,gap/2>bias.max(2)+1e-12),'identity')
    win=(margins>1.e-12).mean((2,3))
    first=((m>=true[:,:,None]-1e-12).sum(2)==1)&((m>=true[:,None,:]-1e-12).sum(1)==1)
    full=first.reshape(2,85,2).all((0,2))
    return dict(gap=gap,perfect=perfect,strict=perfect.all(0),full=full,win=win,bias=bias)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    scores=dict(np.load(D/'cosine.npz'));rep={};out=[];tab=[];results={}
    nms=names(q)
    for name,m in scores.items():
        for k,x in [(name,m),(name+'Adj',adjust(m))]:
            r=results[k]=judge(x)
            if k!=name:need(np.allclose(r['gap'],2*results[name]['gap'],atol=1e-9),'offsets')
            g=r['gap'];ok=r['perfect'];bound=g>0
            a=rep[k]=dict(strict=int(r['strict'].sum()),full=int(r['full'].sum()),possible=int(bound.all(0).sum()),
                  wrongBoth=int((~bound).all(0).sum()))
            for j,fr in enumerate(FRAMES):
                a[fr]=dict(win=cluster(q,r['win'][j]),strict=int(ok[j].sum()),reversed=int((~bound[j]).sum()),
                     positiveFailure=int((bound[j]&~ok[j]).sum()))
            out.append(dict(method=k,card=a['card']['win'][0],profile=a['profile']['win'][0],strict=a['strict'],
                      full=a['full'],possible=a['possible'],wrongBoth=a['wrongBoth']))
            for j in range(85):
                tab.append(dict(case=k+'_'+str(j),genus=nms[4*j]['genus'],card=float(g[0,j]),profile=float(g[1,j]),
                   bias0=float(r['bias'][0,j].max()),bias1=float(r['bias'][1,j].max()),strict=bool(r['strict'][j]),full=bool(r['full'][j])))
    for tag in ['','Adj']:
        k='mlp'+tag;r=rep[k]
        ctl=[v+tag for v in ['att','hs12','hs23','product','embed','lateV']]+(['mlp'] if tag else [])
        for j,fr in enumerate(FRAMES):
            r[fr]['gain']={v:cluster(q,results[k]['win'][j]-results[v]['win'][j]) for v in ctl}
        r['passed']=bool(r['strict']>=43 and r['full']>=43 and all(r[fr]['win'][0]>=.65 and all(
            x[0]>=.05 and x[1]>0 for x in r[fr]['gain'].values()) for fr in FRAMES))
    if first:cpu_log(D)('done',1,1)
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
