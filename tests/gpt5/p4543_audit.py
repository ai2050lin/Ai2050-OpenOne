"""Offline file-chain and independent numeric checks. Non-destructive rerun."""
from p4543_resume import *
from p4543_heads import NAMES as HN
from p4543_frame import NAMES as FN
import re
STAGES='discover rank replay effects unit heads operator formula frame scored'.split()
def readrows(tag,file):
    with (D/tag/'local'/(file+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def run():
    print(now(),'checking',flush=True)
    parent=prev()
    ix={};times={};code={n.name:sha(n) for n in sorted(HERE.glob('p4543_*.py'))}
    for name in STAGES:
        ix[name]=verify(name)
        plan=read(D/name/'offline_plan.json');loc=D/name/'local'
        require(plan['snapshot']==read(SRC/'chain/offline_plan.json')['snapshot'] and
                all(ix[k]==v for k,v in plan['dependencies'].items()),'identity '+name)
        if (loc/'runtime.json').exists():
            rt=read(loc/'runtime.json')
            require(rt['plan']==sha(loc.parent/'offline_plan.json') and rt['receipt']is None and rt['offline'],name)
            lines=(loc/'output.log').read_text(encoding='utf8').splitlines()
            require(' done 'in lines[-1],'progress')
            times[name]=[lines[0],lines[-1]]
    failure=D/'causal/local';rec=read(failure/'index.json')
    require(sha(failure/'index.json')==read(D/'replay/offline_plan.json')['design']['failed'] and rec['state']=='failed' and
        rec['error'].rstrip().endswith('source B2') and rec['plan']==sha(failure.parent/'offline_plan.json'),'failure')
    require(rec['files']['units.npz']==sha(D/'replay/local/units.npz'),'duplicate source')
    present=files(failure)
    require(all(rec['files'][x]==v for x,v in present.items()) and set(rec['files'])-set(present)<={'units.npz'},'retained evidence')
    other=read(D/'estimate/local/index.json')
    require(other['state']=='failed' and other['error'].rstrip().endswith('coverage') and
        sha(D/'estimate/local/index.json')==read(D/'scored/offline_plan.json')['design']['failed']and
        other['files']==files(D/'estimate/local')and sha(D/'estimate/offline_plan.json')==other['plan'],'old dimension')
    X,raw,ixs,u,j,ids,end,diff,same,tok=layout42();m=X['meta']
    require(len(set(m['subject'][ixs]))==426 and len(set(split()[1]))==25,'cohort')
    w=np.load(SRC/'chain/local/chain.npz')
    baseline=[0,1,4,5];results={};outcomes={}
    print(now(),'numerical checks',flush=True)
    for tag,report,names in [('replay','effects',ARMS),('heads','operator',HN),('frame','scored',FN)]:
        loc=D/tag/'local';z=np.load(loc/'intervene.npz')
        for key in ('hs12','h40'):
            a=np.load(loc/(key+'.npy'),mmap_mode='r')
            b=np.load(SRC/'chain/local'/(key+'.npy'),mmap_mode='r')
            require(np.array_equal(a[:,:4],b[:,baseline]),key)
            if tag=='frame':require(np.array_equal(a[:,4],np.load(D/'replay/local'/(key+'.npy'),mmap_mode='r')[:,12]),'pred256')
        for key in ['native','V28','V30']:require(np.array_equal(z[key][:,:4],w[key][:,baseline]),key)
        rr=readrows(report,'effects');beh=readrows(report,'answers')
        require(np.array_equal(z['raw'],raw)and np.array_equal(z['ix'],ixs),'axis')
        for o in [0,1]:
            for pool in ['primary','same']:
                r=np.flatnonzero(((raw<8*413)==(pool=='primary'))&(raw%8>=4)&((raw%4)//2==o)&(np.arange(3000)<2996))
                require(len(r)==(764 if pool=='primary'else 552),'pairs')
                groups,inv,count=np.unique(m['genus'][ixs[r]],return_inverse=True,return_counts=True)
                for mode in ['native','read']:
                    L=z[mode][r,:,:11].astype(float)
                    norm=lambda H:np.sum(np.var(H,axis=-1)/count[inv])
                    want=norm(L[:,1]-L[:,0])
                    choices=L.argmax(-1);choices[(L==L.max(-1,keepdims=True)).sum(-1)>1]=-1
                    correct=choices[:,0]==m['gold'][ixs[r]]
                    take=lambda T:{v['arm']:v for v in T if v['pool']==pool and v['reg']=='1' and v['mode']==mode and v['order']==str(o)}
                    entries=take(rr);answers=take(beh)
                    for i,k in enumerate(names):
                        key='.'.join([tag,pool,str(o),mode,k])
                        score=1-norm(L[:,i]-L[:,1])/want
                        require(abs(score-float(entries[k]['R']))<1.e-10,key)
                        lost=int((correct&(choices[:,i]!=choices[:,0])).sum())
                        require(int(answers[k]['lost'])==lost,'damage')
                        results[key]=score;outcomes[key]=lost
    q=np.load(D/'frame/local/units.npz');src=np.load(D/'replay/local/units.npz')
    quality=q['quality'].astype(float)
    require(np.allclose(src['metrics'][:,0,1],quality[:,0,0]),'z target')
    require(np.allclose(sq(src['onPred']-src['predictTop']),quality[:,0,3],rtol=1e-4,atol=1e-6),'value error')
    require(np.allclose(sq(src['onPred']),quality[:,0,2],rtol=1e-4,atol=1e-6),'correct support')
    out=dict(phase=4543,parent=PREV,offline=True,receipt=None,success=ix,runtime=times,code=code,independent_R=results,lost=outcomes,
        failed=dict(estimate=sha(D/'estimate/local/index.json'),causal=sha(failure/'index.json'),duplicate=rec['files']['units.npz'],retained='replay/local/units.npz'),
        limits='Qwen3-14B, old English flower panel. Host-local audit, no external replication, no edit.')
    early=read(D/'audit.json')
    require(sha(D/'audit.json')=='9aacfa5147a31336cec616f3cda41f7d94e3aa9154fa316c66a835b66eeab6d0'and
        all(early[k]==out[k]for k in ('success','independent_R','runtime','failed','lost')),'early audit')
    out['initial']=sha(D/'audit.json')
    # Check the frame control for an exact-prefix shortcut and shared species pairs.
    fpos=diff.argmax(1);start=(diff|same).argmax(1)
    require(np.array_equal(start,read(D/'frame/offline_plan.json')['starts']),'source starts')
    z=np.load(D/'frame/local/units.npz');row=z['row'];p0=z['pos'];correct=src['oracle']
    ab=np.where((np.arange(3000)<2996)&(raw<8*413)&(raw%4==0))[0]
    ra=ab[raw[ab]%8==4];rs=ab[raw[ab]%8==0]
    cohort=dict(alias=len(ra),scientific=len(rs),aliasAtStart=int(sum(fpos[ra]==start[ra])),
                scientificAtStart=int(sum(fpos[rs]==start[rs])),matched=len(set(raw[ra]//8)&set(raw[rs]//8)))
    data={}
    for label,ind in [('alias',ra),('scientific',rs)]:
        for o in [0,1]:
            keep=np.isin(row,np.r_[ind,ind+1]+2*o)
            for i,zone in enumerate([p0==start[row],(p0==fpos[row])&(p0!=start[row]),p0>fpos[row]]):
                sel=np.flatnonzero(keep&zone&diff[row,p0])
                if not len(sel):continue
                for mode,v in [('constant',src['picked']),('frame',z['frame']),('recipient',z['prior'])]:
                    a=[len(set(v[x])&set(correct[x]))for x in sel]
                    data[f'{label}.{o}.{i}.{mode}']=[len(sel),sum(a),float(np.mean(a)/256)]
    cohort['overlap_micro']=data
    out['diagnostic']=cohort
    path=D/'final.json'
    if path.exists():require(read(path)==out,'audit drift')
    else:save(path,out)
    print(now(),sha(path),len(results),len(ix),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=3):run()
