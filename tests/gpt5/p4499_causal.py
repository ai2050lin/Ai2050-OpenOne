"""Equal-step head interventions on part-dependent name reading with Q and outside keys crossed."""
from p4499_base import *
import p4499_field as cap,p4499_route as route,p4491_factor as live
ROOT=BASE/'causal';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='64b1a2e2d78cd1356a4deeaaa804f770dc02ec6c6817343a75f148d208deb694'
TEST=['base','self','v','own','opposite','q','k','swapW','swapM','q28','q30','k28','k30','shared','reverse',
      'removeQ','removeK','restoreQ','restoreK','rollRQ','rollRK','rollAQ','rollAK']
idx=TEST.index
def prior():route.prior();checkmod(route,PAR)
def design():
    return plan99(__file__,'causal','等幅交换部位查询和名称外竞争的实际颜色效应',
      '交换花果权重造成的颜色变化更多由查询改变驱动，等强度移除和补回均应保留这种优势。',
      '在原模型双头固定实际传入。四格交叉同一名字花果两种查询与非名称键。保留自然、真实换 V、循环错位和重复分支。',
      'Same exposed plants. Reuse P4491 23-way native and float tail with adjacent pins. '
      'D=m sum w(V-T) from crossed Q and non-name K (mask follows K), actual shared name KV. '
      'Perturb only D in the name value replacement at actual terminal heads. Compare own to both swapped as y. '
      'Physical step at each head for Q vs outside removal from own and rescue from both, scaled to length '
      'of own minus both, channel roll control. Require first 15 old native outputs and nominal D for '
      'common arms exactly replicated (base,self,v,opposite,swapW,swapM), native and FP32 replay anchors '
      'max error 1e-4. Require aggregate realized RMS ratio .95..1.05 each frame and step, report tiny steps. '
      'Primary Q effect R>.10, gain>=.05 lower>0 over K and roll, removal and rescue, native nonwhite '
      'ten centered hue per question and species-part interaction both forms. Raw symmetric attribution '
      'projection >.5 lower>.5 and R>.1 both, precision and single-head diagnosis separate. No generalization '
      'or parameter edit. 4000 family bootstrap seed4475 CUDA2700s disk72MiB.',
      dict(route=PAR,arms=TEST),['p4499_field.py','p4499_route.py'],True)
OLD=live.changes
def signals(q,l):
    w,pi,V,T,m,mt,Q=[v[DEV:] for v in packet(l,q)]
    old=OLD(q,l)
    y,p,_=route.arrays(q,l)
    other=np.arange(N)^4
    def write(prob,mass):return np.einsum('ij,ijk->ik',mass[:,None]*prob,V-T)
    own=write(w[:,0],m[:,0]);both=own[other]
    x=p['direct'];query=write(x['w'],x['m'])
    # Q and competitor positions can be crossed even when the receiver remains the original question.
    outside=query[other]
    z=dict(own=own,opposite=both,q=query,k=outside,swapW=write(w[other,0],m[:,0]),swapM=write(w[:,0],m[other,0]))
    for v in ['q','k']:
        for h in HEAD:z[v+str(h)]=z[v] if l==h else own
    for key in ['shared','reverse']:z[key]=write(p[key]['w'],p[key]['m'])
    sizes=np.linalg.norm(own-both,axis=1,keepdims=True)
    need(sizes.min()>0,'contrast')
    for stem,label,start,a,b in [('remove','R',own,query,outside),('restore','A',both,outside,query)]:
        for k,end in [('Q',a),('K',b)]:
            v=end-start
            norm=np.linalg.norm(v,axis=1,keepdims=True)
            need(norm.min()>1.e-14,'step')
            delta=v*(sizes/norm)
            z[stem+k]=start+delta
            z['roll'+label+k]=start+np.roll(delta,1,axis=1)
    result=np.stack([z[k] for k in TEST[3:]]).astype('f')
    for k,v in [('opposite','opposite'),('swapW','byW'),('swapM','byM')]:
        need(np.array_equal(result[idx(k)-3],old[live.idx(v)-3]),'old direction')
    return result
@threadpool_limits.wrap(limits=3)
def run(q,s):
    old=live.prec.extend
    def record(t,net,layer,X,meta,cache,l):
        if l in HEAD:
            a=t.cat([r[2][:,:,:128] for r in cache])
            np.save(D/f'pin{l}.npy',a.contiguous().view(t.uint16).cpu().numpy())
        return old(t,net,layer,X,meta,cache,l)
    need(len(TEST)==live.L,'pinned')
    with patch.multiple(live,D=D,PAR=PAR,changes=signals),patch.object(live.prec,'extend',record):
        live.run(q,s)
def load0():
    z=np.load(D/'scores.npz');base0=np.load(live.D/'scores.npz')
    for k,v in [('base','base'),('self','self'),('v','v'),('opposite','opposite'),('swapW','byW'),('swapM','byM')]:
        need(np.array_equal(z['native'][:,idx(k),:15],base0['native'][:,live.idx(v),:15]),'native '+k)
        need(np.max(abs(z['tail32'][:,idx(k)]-base0['tail32'][:,live.idx(v)]))<1.e-4,'FP32 '+k)
    return z
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    z=load0();f=fam(q);tab=[];summary=[];report={}
    data=[];dose={}
    for l in HEAD:
        pin=f64(np.load(D/f'pin{l}.npy'))
        data.append(pin);g=dose[str(l)]={}
        d=np.load(D/f'd{l}.npy').astype(float)
        if not first:need(np.array_equal(d,signals(q,l)),'steps')
        for j,fr in enumerate(FRAMES):
            ratios={};fraction={}
            def vec(a):return one99(a,j)
            def get(k):return vec(pin[:,idx(k)])
            target=np.linalg.norm(vec(d[0]-d[1]),axis=1)
            for k in TEST[15:]:
                start='own' if k.startswith(('remove','rollR')) else 'opposite'
                actual=np.linalg.norm(get(k)-get(start),axis=1)
                ratios[k]=float(np.linalg.norm(actual)/np.linalg.norm(target))
                fraction[k]=float(np.mean(abs(actual-target)<=.05*target))
            g[fr]=dict(ratio=ratios,within=fraction,ok=bool(all(.95<=x<=1.05 for x in ratios.values())))
    report['dose']=dose;ok=all(x[fr]['ok'] for x in dose.values() for fr in FRAMES)
    log('dose',1,4)
    for i,(mode,v) in enumerate(dict(head=np.concatenate(data,-1),native=ten(center(z['native'])),tail32=ten(center(z['tail32']))).items()):
        for j,fr in enumerate(FRAMES):
            for name,op in [('single',lambda t:t),('interaction',dbl)]:
                def val(k):return op(one99(v[:,idx(k)],j))
                y=val('own')-val('opposite')
                a=val('own')-val('q');b=val('own')-val('k')
                est=dict(query=(y+a-b)*.5,outside=(y+b-a)*.5,rawQ=a,rawK=b,
                    remove=val('own')-val('removeQ'),removeK=val('own')-val('removeK'),
                    restore=val('restoreQ')-val('opposite'),restoreK=val('restoreK')-val('opposite'),
                    rollR=val('own')-val('rollRQ'),rollA=val('rollAQ')-val('opposite'))
                for k in ['swapW','swapM','q28','q30','k28','k30']:est[k]=val('own')-val(k)
                tag=mode+'_'+fr+'_'+name
                block=report[tag]={}
                for k,x in est.items():
                    fit=stats99(q,y,x);block[k]=fit
                    share=ratio((flat(y)*flat(x)).sum(1),(flat(y)**2).sum(1),f)
                    fit['projection']=share
                    if k in ['remove','restore']:
                        ctrl=[k+'K','rollR' if k=='remove' else 'rollA']
                        gain=fit['gainOver']={u:stats99(q,y,x,est[u])['gain'] for u in ctrl}
                        fit['passedAll']=bool(ok and fit['R'][0]>.1 and all(g[0]>=.05 and g[1]>0 for g in gain.values()))
                    summary.append(dict(target=tag,method=k,R=fit['R'][0],lo=fit['R'][1],hi=fit['R'][2],share=share[0],lower=share[1],win=fit.get('passedAll')))
        log(mode,i+2,4)
    for i,row in enumerate(testrows(q)):
        a=z['native'][i,:,:11].argmax(1)
        tab.append(dict(case=row['case_id'],name=row['noun'],**{k:q['design']['colors'][a[j]] for j,k in enumerate(TEST)}))
    return report,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
