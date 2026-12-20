"""Recover P4474 genus after the final-state collection offset. No edited prefix at any layer."""
import p4474_genus as g
from p4474_genus import (ad,r,f,m,np,BASE,late,unit,bias,k,LS,read,save,need,src,execute,file_sha,lines,HERE,b,ci,
    natural,make,threadpool_limits,delta,floats,check_write,parent,HUES,ARMS,NAMES,MODES,compare,masks)
ROOT=BASE/'recover';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='d9d410008a1e6120a59f04519c9b2b0de61649693bfbd75636b6bf25110768bd'
def design():
    q,s=g.match();s=dict(s,failed=REF)
    return make(__file__,'recover','P4474 同属复核从 hs36 断点恢复，保留原判据',
        '同属全剂量复原损失高于异属。','只补原始可见前缀及四个块，已存干预不重做。',
        g.RULE+' Failed before logits due to saving B40 instead of hs40. Carry forward last26,30..36 and '
        'doses, U9998 and masks. Interventions were query terminal only. Recompute one baseline prefix '
        'hs12..36 and verify anchors at all available boundaries, replay B36..39 for all arms, exact original endpoints.',
        q,s,['p4474_native.py','p4474_forecast.py','p4474_rescue.py','p4474_address.py','p4474_genus.py'],
        True,list(range(12,41)),'Recover last36 natural prefixes and final four blocks only for edits.')
def prior():
    need(file_sha(g.D/'index.json')==REF,'failed root')
    g.prior()
    ix=read(g.D/'index.json')
    b.host.reviewed(g.design()[0],g.ROOT,read(g.PF)['preflight_id'])
    need(ix['state']=='failed' and 'expected a non-empty list' in ix['error'] and
        src.inventory(g.D)==ix['files'],'checkpoint')
def run(q,s):
    t,old,log=m.n.runner(D,1800,11)
    t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'];ids=s['ids'];size=len(rows)
    need(q==read(g.D/'questions.json') and read(g.D/'selection.json')==g.match()[1],'source')
    save(D/'questions.json',q)
    last=np.load(g.D/'last36.npy')
    need(last.shape==(size,len(ARMS),5120),'source shape')
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        h=t.from_numpy(np.load(m.D/'prefix12.npy',mmap_mode='r')[ids]).view(t.bfloat16).cuda()
        fields=[[v] for v in h.split(8)]
        prev=t.from_numpy(last).view(t.bfloat16).cuda()
        meta=[old.inputs(net,rows[i:i+8])[1:3] for i in range(0,size,8)]
        for l in range(12,40):
            if l%6==0:check_write(D,2**29)
            with net.block(l) as layer:
                for j,(mask,rot) in enumerate(meta):
                    X=fields[j]
                    if l==36:
                        X=[X[0].clone() for a in ARMS]
                        for i,x in enumerate(X):x[:,-1]=prev[j*8:j*8+8,i]
                    fields[j]=[old.apply(layer,x,mask,rot) for x in X]
            out=t.cat([t.stack([z[:,-1] for z in y],1) for y in fields])
            if l<=35:
                need(np.array_equal(old.bits(out[:,0]),natural(rows,l+1)[:,3]),'prefix replay')
                if l+1 in [26,30,31,32,33,34,35,36]:
                    checkpoint=np.load(g.D/f'last{l+1}.npy')
                    for i in [0,-1]:need(np.array_equal(old.bits(out[:,0]),checkpoint[:,i]),'saved baseline')
            else:np.save(D/f'last{l+1}.npy',old.bits(out))
            log('B'+str(l),l-11,29)
        np.save(D/'scores.npy',r.logits(t,net,out));log('done',29,29)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];L=len(rows);raw=np.load(D/'scores.npy')
    ix,folds=masks(s)
    need(read(D/'questions.json')==q and read(g.D/'folds.json')==[x.tolist() for x in folds],'questions')
    need(all(np.array_equal(np.load(g.D/'picks.npz')[j],ix[j]) for j in 'AM'),'ranking')
    for i in [0,len(ARMS)-1]:
        need(np.array_equal(raw[:,i,:15],natural(rows)[:,:15]),'base')
        for l in (26,30,31,32,33,34,35,36,37,38,39,40):
            need(np.array_equal(np.load((g.D if l<=36 else D)/f'last{l}.npy')[:,i],natural(rows,l)[:,3]),'hs parity')
    pred=b.color(raw.reshape(-1,16),q).reshape(L,-1)
    y=np.array([v['gold'] for v in rows])
    gap=late.g.margins(raw,y)
    z=floats(np.load(g.D/'units.npy')).astype(float)
    x=raw[:,:,:11].astype(float);x-=x.mean(2,keepdims=True)
    da={a:float(np.linalg.norm(v.astype(float))/np.sqrt(L)) for a,v in np.load(g.D/'dose.npz').items()}
    bad=[]
    for arm in ARMS[1:]:
        name,mode=arm.split('_')
        if mode=='mid':continue
        alpha=dict(quarter=.25,half=.5).get(mode,1.)
        if abs(da[arm]/(da[name+'_own']*alpha)-1)>.05:bad.append(arm)
    report=dict(dose=da,bad_dose=bad,hue=compare(x),gap=compare(gap[:,:,None]),z=compare(z[:,:,None]),n=L//8)
    report['eligible']=bool(len(s['blocks'])>=20 and not bad)
    tab=[dict(case_id=v['case_id'],noun=v['noun'],gold=int(y[i]),block=i//8,first=pred[i].tolist(),margin=gap[i].tolist(),
              z=z[i].tolist(),dev=np.linalg.norm(x[i]-x[i,0],axis=1).tolist()) for i,v in enumerate(rows)]
    stats=[dict(arm=a,dose=da.get(a),damage=int(sum(pred[:,j]!=y)),invalid=int(sum(pred[:,j]<0)),
                 dist=float(np.linalg.norm(x[:,j]-x[:,0])/np.sqrt(L))) for j,a in enumerate(ARMS)]
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,2)
