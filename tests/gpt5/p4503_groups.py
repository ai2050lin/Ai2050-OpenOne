"""Frozen development ranking versus all eight V groups and omitted-group native interventions."""
from p4503_base import *
import p4503_engine as en,p4503_select as sel,p4503_split as sp
ROOT=BASE/'groups';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='f5119cfc0c78af8e7226d0507f08118ba4c6ca03a27314f6e00878f584b67ae0'
SUB='a7f81096c618e948f33fb834f2540fe09d05b2cee01ce94c2e0a76c11fa37f9b'
TOP=6;ALT=3;CTRL=7;Q=32
NAMES=['natural','none','V']+['g'+str(i) for i in range(8)]+['pair','withoutTop','single','withoutQ','withoutPair']
SPEC=[[0,'none','none'],[1,'none','none'],[1,'none','all']]+[[1,'none','none'] for i in range(13)]
def prior():prior03();checkmod(sel,SUB);checkmod(sp,PAR)
def design():
    return plan03(__file__,'groups','开发科预选的 G6、G3 及 H32 是否承担 B25 的条件 V 响应',
      '按独立开发集投影强度的排序，G6 或 G6 与 G3 合用能以少数原生通道复现多数 B25 值效应，同时省略它们会显著损伤。',
      '其他四层已切换，单换 B25 末位各 KV 组的 V，相当于将相应五个查询头的输出改为换 V 后的值。其余输出不动。验证第一组及其强头、两组联合与反向留一。',
      'Exposed data; selection by P4503 select on development only. Target change from V conditional on four '
      'others. G6, G6+G3 or H32 require R>.5, signed lower>.5, R gain .10 lower>0 over G7 or G7+G3 '
      '(sum of separate effects for additive pair control) for G6 or pair and over G6 minus H32 (local '
      'difference) for H32. Also require last marginal R>.5 signed lower>.5. Both frames, precisions, '
      'ten/eleven and part/double. Report all eight, nonadditivity and separate behavioral disagreement. '
      'No dose claim until matched controls. Native first15 exact, tail <1e-4, natural h25 exact. '
      '4000 family draws seed4475. CUDA2700s 72MiB.',dict(parent=PAR,selection=SUB,chosen=[TOP,ALT,CTRL,Q],names=NAMES),
      ['p4503_engine.py','p4503_select.py','p4503_interaction.py','p4503_split.py'],True)
def masks():
    h=np.arange(40);g=h//5
    return np.array([g==i for i in range(8)]+[np.isin(g,[TOP,ALT]),g!=TOP,h==Q,h!=Q,~np.isin(g,[TOP,ALT])])
def run(q,s):
    z=read(sel.D/'conclusion.json')
    need(z['rank'][:3]==[TOP,ALT,CTRL] and z['head']==Q,'selection')
    save99(D,q,PAR);pins=np.load(sp.D/'h25.npy',mmap_mode='r')
    def hook(t,h,ix,att):
        target=t.tensor(np.array(pins[ix]),device='cuda').view(t.bfloat16)
        need(t.equal(h[:3],target[:,[0,2,3]].transpose(0,1)),'heads')
        m=t.tensor(masks(),device='cuda').repeat_interleave(128,1)
        h[3:]=t.where(m[:,None,:],h[2:3],h[1:2])
    en.trace(D,q,SPEC,hook)
def check():
    raw,err=en.reference(D,16,[(0,0),(1,9)])
    for mode in ['native','tail32']:
        x=raw[mode];y=np.load(sp.D/'scores.npz')[mode]
        for j in [0,16]:
            a=x[:,2+j,:15];b=y[:,10+j,:15]
            need(np.array_equal(a,b) if mode=='native' else np.max(abs(a-b))<1.e-4,'V')
    return raw,err
def trials(y):
    d={k:y[:,1]-y[:,i] for i,k in enumerate(NAMES)}
    t=d['V'];part=d['g6'];pair=d['pair'];one=d['single']
    for i in range(8):
        yield 'g'+str(i),t,d['g'+str(i)],d['g7'] if i!=CTRL else part
    yield 'pair',t,pair,d['g7']+d['g3']
    yield 'single',t,one,part-one
    for k in ['withoutTop','withoutPair','withoutQ']:
        yield k,t,d[k],np.zeros_like(t)
        yield 'last_'+k,t,t-d[k],np.zeros_like(t)
    yield 'sum',t,sum(d['g'+str(i)] for i in range(8)),pair
    yield 'pairSum',pair,part+d['g3'],np.zeros_like(t)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    x,err=check();rep=dict(anchor=err);out=[];top=x['native'][:,:,:11].argmax(-1)
    log=cpu_log(D) if first else lambda *a:None
    for i,(mode,label,v) in enumerate(views03(x)):
        for fr,y in panels03(v):
            block='_'.join([mode,label,fr]);r=rep[block]={}
            for k,t,a,c in trials(y):
                z=r[k]=fit01(q,t,a,c)
                out.append(dict(target=block,arm=k,R=z['R'][0],signed=z['signed'][0],gain=z['gain'][0]))
            for k,l in [('g6','Top'),('pair','Pair'),('single','Q')]:
                last=r['last_without'+l]
                r[k]['qualified']=bool(passed03(r[k]) and last['R'][0]>.5 and last['signed'][1]>.5)
        log(mode+label,i+1,4)
    return rep,en.records(q,x,NAMES),out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
