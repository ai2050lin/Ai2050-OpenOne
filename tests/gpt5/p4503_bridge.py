"""Transfer the B25 V-induced change between contexts, names and species, and match projected dose."""
from p4503_base import *
import p4503_engine as en,p4503_split as sp,p4503_select as sel
ROOT=BASE/'bridge';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='f5119cfc0c78af8e7226d0507f08118ba4c6ca03a27314f6e00878f584b67ae0'
SUB='a7f81096c618e948f33fb834f2540fe09d05b2cee01ce94c2e0a76c11fa37f9b'
NAMES=['base','solo','others','late','lateBySolo','soloByLate','alias','other','peer','wording','mean','G6','G7','roll','Q32','pair']
SPEC=[[0,'none','none'],[0,'none','all'],[1,'none','none'],[1,'none','all']]+[[1,'none','none'],[0,'none','none']]+[[1,'none','none'] for _ in range(10)]
def prior():prior03();checkmod(sp,PAR);checkmod(sel,SUB)
def design():
    return plan03(__file__,'bridge','B25 换 V 的位移在何处依赖物种与上下文，控制写入强度',
       '若条件性主要来自末位背景，跨背景调换注意力输出位移仍可重现交互。若位移是通用部位信号，跨科共用亦可恢复物种差。',
       '保存的头输出先相减，在对侧接收状态上相加。另测同种异名、同属错配、改写、异科均值。另将预选组、错组和循环错位依照每题 O 投影长度匹配。',
       'Exposed. At B25 before O transfer V-induced head-output difference, leaving all other paths of receiver. '
       'Primary cross-background: predict interaction (late minus solo) with the opposite vector on each side, '
       'and predict late response with non-target vectors. Recovery R>.75 lower>.60 for a generic source on '
       'both part and double. Alias specificity requires gain>=.10 lower>0 over wrong name. Also compare preselected '
       'G6, H32 and G6+G3 with G7 and cyclic shift, all rescaled to full per-case norm after O. Require '
       'frame RMS ratio after BF16 within .95..1.05, R>.50 signed lower>.5, gains .10 lower>0. All criteria both '
       'precisions and frames 10/11. Nominal dose tied to target, no identity claim. Anchor first15 exact, '
       'tail max <1e-4. 4000 family draws seed4475. CUDA2700s 72MiB.',dict(parent=PAR,selection=SUB,arms=NAMES),
       ['p4503_engine.py','p4503_interaction.py','p4503_split.py','p4503_select.py'],True)
def by_family(q,d):
    # Mean from other families, mixing both name types. Keep wording and queried part only.
    vals=d.reshape(2,85,2,4,-1)
    f=fam(q);u=np.empty_like(vals)
    for k in np.unique(f):
        u[:,f==k]=vals[:,f!=k].mean((1,3),keepdims=True)
    return u.reshape(d.shape)
def run(q,s):
    save99(D,q,PAR)
    h=f64(np.load(sp.D/'h25.npy')).astype('f')
    solo=h[:,1]-h[:,0];late=h[:,3]-h[:,2];mean=by_family(q,late)
    j=np.arange(N)
    donor=[solo,late,late[j^1],late[j^3],late[j^2],late[(j+680)%N],mean]
    doses=[]
    def hook(t,x,ix,att):
        ref=t.tensor(h[ix],device='cuda')
        need(t.equal(x[:4].float().transpose(0,1),ref),'heads')
        for i,d in enumerate(donor,4):
            x[i]=x[0 if i==5 else 2].float()+t.tensor(d[ix],device='cuda')
        delta=x[3].float()-x[2].float();w=att.o_proj.weight.float()
        hv=t.arange(40,device='cuda').repeat_interleave(128);g=hv//5
        columns=t.stack([delta*(g==6),delta*(g==7),delta.roll(1,1),delta*(hv==32),delta*((g==6)|(g==3))])
        def norm(z):return (z@w.T).square().sum(-1).sqrt()
        n=norm(delta);a=norm(columns)
        need((a>0).all() and (n>0).all(),'dose degeneracy')
        ratio=n[None]/a
        x[11:]=x[2].float()[None]+columns*ratio[:,:,None]
        applied=norm(x[11:].float()-x[2].float()[None])
        doses.append(t.cat([n[:,None],a.T,applied.T],1))
    en.trace(D,q,SPEC,hook)
    import torch
    np.save(D/'dose.npy',torch.cat(doses).cpu().numpy())
def verify03():
    z,e=en.reference(D,16,[(0,0),(2,9)])
    for mode in ['native','tail32']:
        x=z[mode];ref=np.load(sp.D/'scores.npz')[mode]
        for j in [0,16]:
            y=x[:,j:j+4,:15];a=ref[:,np.array([0,2,8,10])+j,:15]
            need(np.array_equal(y,a) if mode=='native' else np.max(abs(y-a))<1.e-4,'V')
    return z,e
def candidates(y):
    a=y[:,0]-y[:,1];t=y[:,2]-y[:,3]
    b=y[:,2]-y[:,4];c=y[:,0]-y[:,5]
    yield 'interaction',t-a,b-c,np.zeros_like(t)
    yield 'sameSolo',t-a,b-a,np.zeros_like(t)
    yield 'sameLate',t-a,t-c,np.zeros_like(t)
    yield 'soloByLate',a,c,np.zeros_like(a)
    for i,k in enumerate(NAMES):
        if i>=4 and i!=5:yield k,t,y[:,2]-y[:,i],y[:,2]-y[:,7] if i==6 else np.zeros_like(t)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    z,err=verify03();out=[];rep=dict(anchor=err)
    dose=np.load(D/'dose.npy').astype(float)
    need(dose.shape==(N,11) and np.isfinite(dose).all(),'measure')
    rep['dose']={fr:dict(zip(NAMES[11:],(a[6:]/a[0]).tolist())) for fr,a in zip(FRAMES,[np.linalg.norm(m,axis=0) for m in np.split(dose,2)])}
    log=cpu_log(D) if first else lambda *a:None
    for i,(mode,label,v) in enumerate(views03(z)):
        for fr,y in panels03(v):
            block='_'.join([mode,label,fr]);r=rep[block]={}
            data={k:(t,p,c) for k,t,p,c in candidates(y)}
            for k,(t,p,c) in data.items():
                w=r[k]=fit01(q,t,p,c)
                w['good']=bool(w['R'][0]>.75 and w['R'][1]>.60)
                if k in ['G6','Q32','pair']:
                    w['gains']={b:stats99(q,t,p,data[b][1])['gain'] for b in ['roll','G7']}
                    w['matched']=bool(w['R'][0]>.5 and w['signed'][1]>.5 and
                      all(b[0]>=.10 and b[1]>0 for b in w['gains'].values()) and
                      all(.95<=d<=1.05 for d in rep['dose'][fr.split('_')[0]].values()))
                out.append(dict(target=block,arm=k,R=w['R'][0],signed=w['signed'][0],recovery=w['good'],matched=w.get('matched')))
        log(mode+label,i+1,4)
    return rep,en.records(q,z,NAMES),out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
