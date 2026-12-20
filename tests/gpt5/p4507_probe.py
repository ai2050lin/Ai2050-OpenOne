"""Natural and swapped contexts, with reciprocal B34 U interventions."""
from p4507_base import *
import p4507_mediation as md,p4507_capture as cp
ROOT=BASE/'probe';D=ROOT/'local'
def prior():prior07()
def design():
    return plan07(__file__,'probe','固定两个物种读取头后，直接恢复或复刻 B34 第 9998 单元',
      '若 9998 是双头改变颜色的主要中介，恢复原值及反向单独复刻均应重建大部分双头颜色变化，并胜过等量错列。若它只对应白色，去白后不成立。',
      '沿用 85 对已见植物。在原题末位和 P4506 同属交换末位各做 16 臂，固定两头、两邻和四头，另在 B34 下投影之前交换原生乘积。核验真实写入和输出。同步保存此前未采的早段头路径供按科预报。',
      'Known data. Primary target Y(pair)-Y(free) in natural and peer E, single and double both frames. '
      'Pass each contrast for copy and restore if R>.10 and gain>=.05 with positive family lower vs both matched 9999-column and rolled controls. '
      'Dominance also R>.50 and signed lower>.50. Whole MLP vs rolled whole. Residual of remaining units descriptive. '
      'Require realized aggregate MLP RMS ratio [.95,1.05] vs each control per mode, context, direction and frame. '
      'Report separate white-v-rest and centered 10/11, native and FP32 B28-tail, top disagreements and agreement across directions. '
      'Do not infer storage or fraction mediated from R. Anchor P4506 5 arms first15 & 9998 exact, FP32 tail abs <1e-4. '
      '4000 family draws seed4475. CUDA2700s, 72MiB ordinary + 1024MiB raw fields. E at B23. No change to disk weights.',
      dict(arms=md.LABELS,mask=md.PIN,unit=9998,wrong=9999,checkpoints=cp.LAYERS,sites=cp.SITES),[],True)
def run(q,s):save99(D,q,REF07);cp.trace(D,q)
def verify_sources(q):
    arms=[(0,0),(16,16),(17,21),(18,26),(19,31)]
    checks=en.match(D,[(rr06.D,arms)])
    meta=np.load(D/'positions.npz')
    need(np.all(meta['name']==masks99(q)[0]) and np.all(meta['part']==strata(q)[DEV:]),'positions')
    for l in cp.LAYERS:
        z=np.load(D/f'B{l}.npz')
        need(set(z.files)==set(cp.SITES),'field')
        for k in z.files:
            x=z[k];need(x.dtype==np.uint16 and x.shape[0]==N and np.isfinite(f64(x)).all(),'values '+k)
    h=np.load(D/'head28.npy');need(np.array_equal(h[:,0],h[:,1]) and np.array_equal(h[:,2],h[:,3]),'pre-head28')
    with np.load(D/'swap.npz') as z:
        for name,raw,y in [('native',np.load(D/'unit.npy'),z['after']),('tail32',z['fp'],z['fp_after'])]:
            for i in range(32):
                a=i//16*16+(i%2)
                if i%16<4:a=i
                b0=a^1 if i%16 in [4,5] else a
                need(np.array_equal(raw[:,i],raw[:,a]) and np.array_equal(y[:,i],raw[:,b0]),'swap '+name+str(i))
            need(z[name].shape==(N,24,2) and np.isfinite(z[name]).all(),'dose')
    return checks
def ix(s,k,d):return 16*s+4+2*md.TYPES.index(k)+d
def winner(q):
    raw=np.load(D/'scores.npz');rep={};top={}
    for mode in ['native','tail32']:
        a=raw[mode][:,:,:11];top[mode]=a.argmax(2)
        need((margin(a)>=0).all(),'nonfinite')
    for s,ctx in enumerate(['original','peerE']):
        k0=s*16;rep[ctx]={}
        for mode,t in top.items():
            a=t[:,k0];b0=t[:,k0+1];flip=a!=b0
            r=rep[ctx][mode]=dict(changes=int(flip.sum()),white=int((flip&((a==9)|(b0==9))).sum()))
            for k in md.TYPES:
                x,y=[t[:,ix(s,k,d)] for d in [0,1]]
                r[k]=dict(copy=int((flip&(x==b0)).sum()),restore=int((flip&(y==a)).sum()),
                       both=int((flip&(x==b0)&(y==a)).sum()),extra=int((~flip&((x!=a)|(y!=a))).sum()))
        v,w=top.values();a=v[:,k0];b0=v[:,k0+1];flag=(a!=b0)&(a==w[:,k0])&(b0==w[:,k0+1])
        white=(a==9)|(b0==9)
        stable=rep[ctx]['repeated']=dict(changes=int(flag.sum()),white=int((flag&white).sum()))
        for k in md.TYPES:
            ok=flag.copy()
            for t in top.values():ok&=(t[:,ix(s,k,0)]==b0)&(t[:,ix(s,k,1)]==a)
            stable[k]=dict(both=int(ok.sum()),white=int((ok&white).sum()))
    return rep
def dosage(z,j,s,d,k,c):
    def mag(name):
        a=one99(z,j)[:,12*s+2*md.TYPES.index(name)+d].astype(float)
        return np.sqrt(a.mean(0))
    return (mag(k)/np.maximum(mag(c),1e-20)).tolist()
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    report=dict(anchor=verify_sources(q),top=winner(q),tests={});out=[]
    dose=np.load(D/'swap.npz')
    for mode,spaces in data07(D):
        for space,v in spaces.items():
            for target,x in views07(v):
                j=FRAMES.index(target.split('_')[0])
                for a,ctx in enumerate(['original','peerE']):
                    off=16*a;t=x[off+1]-x[off]
                    for d,way in enumerate(['copy','restore']):
                        label='_'.join([mode,space,ctx,way,target])
                        row=report['tests'][label]={}
                        w={k:x[ix(a,k,d)]-x[off] if not d else x[off+1]-x[ix(a,k,d)] for k in md.TYPES}
                        for k,c in [('unit','wrong'),('unit','rolled'),('whole','rollwhole'),('rest','whole')]:
                            name=k+'_'+c;u=row[name]=fit01(q,t,w[k],w[c])
                            u['norm']=dosage(dose[mode],j,a,d,k,c)
                            u['effectRMS']=float(np.sqrt(np.mean(w[k]**2)))
                            u['targetRMS']=float(np.sqrt(np.mean(t**2)))
                            u['ok']=bool(k!='rest' and .95<=u['norm'][0]<=1.05 and u['R'][0]>.10 and u['gain'][0]>=.05 and u['gain'][1]>0)
                            u['dominant']=bool(u['ok'] and u['R'][0]>.5 and u['signed'][1]>.5)
                            out.append(dict(target=label,arm=name,R=u['R'][0],low=u['R'][1],gain=u['gain'][0],signed=u['signed'][0],
                                ratio=u['norm'][0],ok=u['ok'],dominant=u['dominant']))
    tab=en.records(D,q)
    if first:cpu_log(D)('complete',1,1)
    return report,tab,out
if __name__=='__main__':launch07(ROOT,design,run,score,prior,True)
