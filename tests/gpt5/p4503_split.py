"""B25 position x K/V x four-block background with frozen P4502 endpoints."""
from p4503_base import *
import p4503_engine as engine,p4503_interaction as inter
ROOT=BASE/'split';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='a1dfa47374ee93baacc270bb62ae9e087272b33d232c07b6fec730538f6f486b'
PAIRS=[['none','none'],['all','all'],['none','all'],['all','none'],['none','cue'],['none','after'],['cue','none'],['after','none']]
LABELS=['base','KV','V','K','Vcue','Vafter','Kcue','Kafter']
SPEC=[[bg,*pair] for bg in [0,1] for pair in PAIRS]
NAMES=[b+k for b in ['alone_','last_'] for k in LABELS]
def prior():prior03();checkmod(inter,PAR)
def design():
    return plan03(__file__,'split','区分 B25 部位词和后继位置，修正位置变量复用',
      'B25 的条件增量集中在 V。直接部位词 V 比后继重编码更能预测花果与同属双差。',
      '原 positions 在启动前截停，保留原判据。保持其他四层全部原题或全部换成另一部位。B25 全换、仅换 K、仅换 V，再各拆部位词和后继，核开头相同位置零差。复现 keys 四个端点。保留四种原生头输出。',
      'Exposed. D=baseline minus true pooled, target change due to KV, separately in two backgrounds and '
      'their interaction last-alone. V vs K for target. For V or K separately, cue vs later suffix for its own '
      'effect. Dominance requires R>.5, signed lower>.5, gain >=.10 lower>0 over comparator on part and '
      'double both frames, 10/11 colors and both precisions per background. Prefix through before cue must '
      'be identical. Four corners equal P4502 first15 native, unit exact, tail <1e-4. 4000 draws seed4475 '
      'by family. CUDA2700s 72MiB.',dict(parent=PAR,arms=SPEC),['p4503_engine.py','p4503_interaction.py'],True)
def run(q,s):save99(D,q,PAR);engine.trace(D,q,SPEC,keep=[0,2,8,10])
def contrasts(y):
    a=y[:,0:1]-y[:,:8];b=y[:,8:9]-y[:,8:]
    return dict(alone=a,last=b,interaction=b-a)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    x,err=engine.reference(D,16,[(0,0),(1,8),(8,9),(9,1)])
    h=f64(np.load(D/'h25.npy')).reshape(N,4,40,128)
    need(np.isfinite(h).all(),'h25')
    u=h[:,1]-h[:,0];w=h[:,3]-h[:,2]
    rep=dict(anchor=err,headRatio=float(np.linalg.norm(u-w)/np.linalg.norm(w)));out=[]
    log=cpu_log(D) if first else lambda *a:None
    for i,(mode,label,v) in enumerate(views03(x)):
        for fr,y in panels03(v):
            for bg,p in contrasts(y).items():
                block='_'.join([mode,label,fr,bg]);r=rep[block]={}
                for t,j,k in [(1,2,3),(2,4,5),(3,6,7)]:
                    for b,c in [(j,k),(k,j)]:
                        z=r[LABELS[b]]=fit01(q,p[:,t],p[:,b],p[:,c])
                        z['qualified']=passed03(z)
                        out.append(dict(target=block,arm=LABELS[b],R=z['R'][0],signed=z['signed'][0],passed=z['qualified']))
        log(mode+label,i+1,4)
    return rep,engine.records(q,x,NAMES),out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
