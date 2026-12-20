"""Conditional head intervention using early natural vectors and their amplitude controls."""
from p4501_base import *
import p4501_field as field,p4501_source as src1,p4501_cross as cross
from unittest.mock import patch
ROOT=BASE/'mix';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='eebf8c27a14d4b10c54c032503d818b19ff0df1777afdc55417ef4b66dfb9ac3'
SUB='67d7dd5a4348f7e1e6ce3beb6c672e37d7ecbe544f4f742eb18f3ec14233ce9a'
TEST=['base','self','v','own','res23','start','end','fixed','gain','global','ratio','att','mlp','stepA','stepM','roll',
      'predPart','truePart','trueSpecies','trueBoth','predSpecies','predBoth','partOnly']
idx=TEST.index
def prior():prior01();checkmod(src1,SUB);checkmod(cross,PAR)
def design():
    return plan01(__file__,'mix','固定后层权重实测早期投影的缩放和方向，抹平部位或物种差',
    '由原生接收题恢复部位差的能力强于物种差。早期名称投影中，按词片归一化及前馈方向优于总体缩放与注意力方向。',
    '同一批预测与真实传入对花果取均值或跨物种取均值后再实测，控制平均后再过非线性。另固定真实头权重，实际改变传入向量。',
    'Exposed follow-up after cross and source. Pool D across part before intervention vs across species '
    'or both, only within frame and register. Primary part pooling R>.75 lower>.60, gain>=.10 lower>0 '
    'over each alternative on double difference vs unpooled, both actual and predicted, both precisions '
    'and frames. No identity predictor. Separate diagnostic conditional on actual attention: projected '
    'hs23 natural vs frozen hs12 inverse RMS, common developer absolute gain, common developer gain ratio '
    'and denominator only; R>.1 gain .05 lower>0 over all on actual V species and doubles. '
    'From hs12 to hs23, equal-length natural MLP vs attention direction (head step norm, realized aggregate '
    '.95..1.05) and rolled MLP. Target actual end-start, R>.1 gain .05 lower>0 both contrasts and '
    'frames at both precisions. Off-manifold diagnostic, not upstream intervention. Reproduce base self '
    'v own res23 P4500 native first15 exact and tail error <1e-4. 4000 family draws seed4475. CUDA2700s 72MiB.',
    dict(arms=TEST,cross=PAR,source=SUB),['p4501_field.py','p4501_source.py','p4501_receiver.py','p4501_cross.py'],True)
def states():
    def raw(i):return f64(field.state(i))
    a=raw(24);z=a;m=np.zeros_like(a)
    for k in range(12,23):
        b0=raw(2*k+1);z=raw(2*k+2);m+=z-b0
    return a,z,a+m,z-m
def signals(q,l,x):
    a,z,u,v=x;b0=np.load(span89.D/f'b{l}.npz')
    W=f64(b0['V'])*f64(b0['gamma'])[None,:]
    def g(h):return (np.mean(h*h,axis=1,keepdims=True)+float(b0['epsilon']))**-.5
    M=rank89.operator(q,packet(l,q))
    def calc(h,r):return M((h@W.T)*r)[DEV:]
    g0=g(a);g1=g(z)
    dev=geom01(q)[2]<DEV//2
    p=dict(start=calc(a,g0),end=calc(z,g1),fixed=calc(z,g0),gain=calc(a,g1),att=calc(v,g(v)),mlp=calc(u,g(u)),
           ratio=calc(z,g0*np.mean((g1/g0)[dev])),**{'global':calc(z,np.mean(g1[dev]))})
    ref=np.load(rp.D/f'd{l}.npy')
    for k in ['own','res23']:p[k]=ref[rp.idx(k)-3].astype(float)
    def norm(h):return np.linalg.norm(h,axis=1,keepdims=True)
    size=norm(p['end']-p['start'])
    for k,label in [('att','stepA'),('mlp','stepM')]:
        delta=p[k]-p['start'];need(min(size.min(),norm(delta).min())>1.e-12,'step')
        p[label]=p['start']+size*unit0(delta)
    p['roll']=p['start']+np.roll(p['stepM']-p['start'],1,1)
    r=np.arange(N)
    for name,arm in [('pred','res23'),('true','own')]:
        y=p[arm]
        p[name+'Part']=.5*(y+y[r^4])
        p[name+'Species']=.5*(y+y[r^2])
        p[name+'Both']=.5*(p[name+'Part']+p[name+'Part'][r^2])
    p['partOnly']=p['own']-p['truePart']
    return np.stack([p[k] for k in TEST[3:]]).astype('f')
@threadpool_limits.wrap(limits=4)
def run(q,s):
    need(len(TEST)==live.L,'arms')
    x=states();prepared={l:signals(q,l,x) for l in HEAD};del x
    old=live.prec.extend
    def record(t,net,layer,X,meta,cache,l):
        if l in HEAD:
            a=t.cat([r[2][:,:,:128] for r in cache])
            np.save(D/f'pin{l}.npy',a.contiguous().view(t.uint16).cpu().numpy())
        return old(t,net,layer,X,meta,cache,l)
    with patch.multiple(live,D=D,PAR=PAR,changes=lambda grid,l:prepared[l]),patch.object(live.prec,'extend',record):
        live.run(q,s)
def check(q,first):
    raw=np.load(D/'scores.npz');base0=np.load(rp.D/'scores.npz')
    for k in TEST[:5]:
        need(np.array_equal(raw['native'][:,idx(k),:15],base0['native'][:,rp.idx(k),:15]),'native '+k)
        need(np.max(abs(raw['tail32'][:,idx(k)]-base0['tail32'][:,rp.idx(k)]))<1.e-4,'FP32 '+k)
    ratios={};r=np.arange(N)
    if not first:x=states()
    for l in HEAD:
        a=np.load(D/f'd{l}.npy')
        if not first:need(np.array_equal(a,signals(q,l,x)),'interventions')
        for u in ['true','pred']:
            for name,t in [('Part',4),('Species',2),('Both',6)]:
                v=a[idx(u+name)-3];need(np.array_equal(v,v[r^t]),'constant')
        pin=f64(np.load(D/f'pin{l}.npy'))
        for j,fr in enumerate(FRAMES):
            def step(k):return np.linalg.norm(one99(pin[:,idx(k)]-pin[:,idx('start')],j))
            ratios[str(l)+fr]={k:float(step(k)/step('end')) for k in ['stepA','stepM','roll']}
    return raw,ratios
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    z,rat=check(q,first);ok=all(.95<=v<=1.05 for a in rat.values() for v in a.values())
    rep={'dose':rat};tab=[];out=[]
    for i,mode in enumerate(['native','tail32']):
        v=ten(center(z[mode]));effects={k:v[:,0]-v[:,idx(k)] for k in TEST[2:]}
        for label,fn in metrics00():
            p={k:fn(y) for k,y in effects.items()}
            for name,ref,arms in [('early','v',['end','start','fixed','gain','global','ratio','att','mlp']),
              ('step','end',['stepM','stepA','roll','mlp','att']),
              ('pred','res23',['predPart','predSpecies','predBoth']),
              ('true','own',['truePart','trueSpecies','trueBoth','partOnly'])]:
                target=mode+'_'+name+'_'+label;r=rep[target]={}
                def get(k):return p[k]-p['start'] if name=='step' else p[k]
                y=get(ref)
                for k in arms:
                    a=r[k]=stats99(q,y,get(k))
                    if k==arms[0]:
                        ctl={'early':['fixed','gain','ratio','global'],'step':['stepA','roll'],
                             'pred':arms[1:3],'true':arms[1:3]}[name]
                        gains=a['controls']={j:stats99(q,y,get(k),get(j))['gain'] for j in ctl}
                        pool=name in ['pred','true']
                        a['all']=bool((name!='step' or ok) and (a['R'][0]>.75 and a['R'][1]>.60 if pool else a['R'][0]>.10)
                            and all(g[0]>=(.10 if pool else .05) and g[1]>0 for g in gains.values()))
                    out.append(dict(target=target,arm=k,R=a['R'][0],low=a['R'][1],high=a['R'][2],passed=a.get('all')))
        log(mode,i+1,2)
    tops=z['native'][:,:,:11].argmax(2)
    for i,row in enumerate(testrows(q)):
        tab.append(dict(case=row['case_id'],noun=row['noun'],**{k:q['design']['colors'][tops[i,idx(k)]] for k in TEST}))
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
