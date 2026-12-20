"""Post hoc failed-run audit. No model or new examples. Preserve exact parity on all metrics that enter any decision."""
import p4471_paths as ps
from p4471_early import *
ROOT=BASE/'audit';PF=ROOT/'preflight.json';D=ROOT/'local'
RAW=ps.D
INDEX='754dddf9e7630362bcf777b5d85f16836c87fe1a72e1b3b7d361d53fa1c58345'
def design():
    q=data();s=dict(arms=ARMS,ref=INDEX,plan=file_sha(ps.ROOT/'plan.json'),seed=4440)
    p,_,_=make(__file__,'audit','P4471 复核自然末位与未用归一项的差别，复算全部早层干预',
        '复用已完成 GPU 采集，保留首次严门失败。','11色、前两名 ID 和分数逐项一致且原生末位相同。',
        '原始分数不改，检查第 16 列以外所有列逐位相同。',RULE+' CPU offline recovery. Failed first parity on unused global logsumexp rows 707 and 716, each 1 FP32 step. '
        'Require all 730 raw native hs40 and columns 0..14 exact, global LSE discrepancies limited to known two last-batch cases, at most one float32 step. '
        'Post hoc technical scope correction only. No scoring or threshold changes to 15 decision fields. CPU 600s.',q,s,['p4471_paths.py'],False)
    p['acquisition']['capture']['boundary']='Cached P4471 full-model BF16 run. No new forward.'
    validate_plan(p)
    return p,q,s
def prior():
    need(file_sha(RAW/'index.json')==INDEX,'index')
    idx=read(RAW/'index.json')
    need(idx['state']=='failed' and 'first parity' in idx['error'] and idx['files']==src.inventory(RAW),'failed index')
    need(ps.design()[0]==read(ps.ROOT/'plan.json') and digest(ps.design()[0])==read(ps.PF)['plan_sha256'],'plan')
    ps.prior()
def run(q,s):save(D/'source.json',dict(index=INDEX,prior=file_sha(ps.PF)))
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];n=len(rows)
    need(read(RAW/'questions.json')==q,'inputs')
    a=np.load(RAW/'scores.npy')
    baseline=expected(rows);value=a[:,0]
    need(np.array_equal(value[:,:15],baseline[:,:15]) and np.isfinite(a).all(),'all decision scores')
    diff=np.abs(value[:,15]-baseline[:,15]);changed=np.flatnonzero(diff)
    need(changed.tolist()==[707,716] and (diff<=np.spacing(baseline[:,15])).all(),'ulp')
    endpoint=np.load(RAW/'last40.npy',mmap_mode='r')
    prev=np.load(g.D/'last40.npy',mmap_mode='r')
    need(np.array_equal(endpoint[336:n,0],prev[[x['original'] for x in rows[336:]],0]),'guard')
    trace=dict(rows=n,columns=15,hs40_exact=n,changed=[dict(row=int(i),case_id=rows[i]['case_id'],
        before=float(baseline[i,15]),after=float(value[i,15])) for i in changed])
    if first:save(D/'parity.json',trace)
    need(read(D/'parity.json')==trace,'parity')
    for l in [5,8,13,28]:
        ref=np.load(br.D/f'span{l:02d}.npy',mmap_mode='r')
        cur=np.load(RAW/f'role{l}.npy',mmap_mode='r')[:len(ref)]
        need(np.array_equal(cur[:,0] if l==28 else cur,ref),'roles')
    for l in [25,28,29,34,35,40]:
        hs=np.load(tr.n.D/f'main_hs{l:02d}.npy',mmap_mode='r')
        last=np.load(RAW/f'last{l}.npy',mmap_mode='r')
        need(np.array_equal(last[:336,0],hs[[x['source'] for x in rows[:336]],3]),'position')
    for k in ['heads','units']:
        seq=np.load(RAW/(k+'.npy'))[:n]
        need(all(np.array_equal(seq[:,i],seq[:,0]) for i in range(seq.shape[1]-3,seq.shape[1])),'reset')
    def key(x):return np.array([r[x] for r in rows])
    Y=key('gold');mate=np.arange(n)^1;T=Y[mate];ids=key('pair')
    pred=b.color(a.reshape(-1,16),q).reshape(a.shape[:2])
    need(np.array_equal(pred[:,0],Y),'baseline')
    d=h.margin(a,Y,T)
    ref=h.margin(np.stack([a[:,0],a[mate,0]],1),Y,T)[:,1]
    z=f64(np.load(RAW/'units.npy')[:n]);u=z-z[:,:1];uz=z[mate,0]-z[:,0]
    X,names=contrasts(d)
    table=[];stats=[];result={};signs=[]
    for panel in ['new','known','organ','same']:
        condition=key('panel')==panel
        valid=len(np.unique(ids[condition]))>=20 and (pred[condition,8]==T[condition]).mean()>=.5
        ok=True
        for group in ['all','NP','PN']:
            sub=condition if group=='all' else condition&(key('order')==group)
            hit=pred==T[:,None];drop=pred!=Y[:,None]
            if panel!='same':
                beta,lo,hi=projections(X[sub],ref[sub],ids[sub])
                unit=h.project(u[sub],uz[sub]) if uz[sub]@uz[sub]>0 else None
                if group!='all':
                    valid&=bool(beta[8]>0)
                    ok&=bool(beta[3]>=.1 and beta[18]>=.1 and lo[18]>0)
                    if panel!='organ':signs.append(int(beta[16]>=.05 and lo[16]>0)-int(beta[16]<=-.05 and hi[16]<0))
            for j,k in enumerate(names if panel!='same' else ARMS):
                rec=dict(panel=panel,group=group,arm=k,n=int(sub.sum()),pairs=len(np.unique(ids[sub])),
                   hit=None,both=None,damage=None,beta=None,lo=None,hi=None,unit=None)
                if j<len(ARMS):
                    rec.update(hit=int(hit[sub,j].sum()),both=int((sub[::2]&hit[::2,j]&hit[1::2,j]).sum()),damage=int(drop[sub,j].sum()))
                if panel!='same':
                    rec.update(beta=float(beta[j]),lo=float(lo[j]),hi=float(hi[j]),unit=float(unit[j]) if j<len(ARMS) and unit is not None else None)
                stats.append(rec)
        if panel!='same':result[panel]=dict(positive=bool(valid),signal=bool(valid and ok))
    result['order_contrasts']=signs
    result['stronger']='M' if min(signs)>0 else 'A' if max(signs)<0 else None
    for i,x in enumerate(rows):
        table.append(dict(case_id=x['case_id'],panel=x['panel'],pair=x['pair'],order=x['order'],own=int(Y[i]),other=int(T[i]),
             first=pred[i].tolist(),margin=d[i].tolist(),natural=float(ref[i]),z=z[i].tolist()))
    return result,table,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
