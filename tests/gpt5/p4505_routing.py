"""Test P4504's source routing against the specified species and part, before replay."""
from p4505_base import *
ROOT=BASE/'routing';D=ROOT/'local';PF=ROOT/'preflight.json'
def prior():prior05()
def design():
    return plan05(__file__,'routing','分开核验后缀的物种与部位，复用独立四层切换对照',
      '若物名和后文分离时四层的后文误用了原部位，旧误差应当与撤销四层部位切换的方向一致。',
      '对每个题、每个条件和每层检查后文来源。再用 P4503 同题原背景和切换四层的差解释未加 B25 提示时的旧偏差，不拟合。',
      'Exposed. The intended source must match species, part and visible cue on all four switched layers '
      'and 13 remaining layers. A single wrong source invalidates the partial-swap interpretation. '
      'Old pre-shift error = partial N or S minus joint C. Compare to removing the four swaps on the '
      'original question and its opposite-part counterpart. Single and pair mean R>.5 signed lower>.5 '
      'gain>=.1 lower>0 both frames 10/11, both precisions and both head doses. Diagnostic only. '
      '4000 family draws seed4475. CPU900s 72MiB.',dict(bridge4=FOUR))
def run(q,s):save99(D,q,REF05)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=testrows(q);strata(q);i=np.arange(N);out=[];tab=[];rep={}
    src0=(HERE/'p4504_bank.py').read_text('utf8')
    for txt in ['idC=donor(4*C)','perm=t.arange(8,device=\'cuda\')^2','raw[perm],rot','buff.copy_(t.where(S[cut','(va if side else ka)[None,:,:,sx:-1]']:
        need(txt in src0,'old source changed')
    for j in [0,2]:
        for part in [0,4]:
            expected=i^j^part
            actual=i^2 if j else i^part
            x=[rows[k]['field']!=rows[l]['field'] for k,l in zip(actual,expected)]
            need(all(rows[k]['noun']==rows[l]['noun'] for k,l in zip(expected,actual)),'identity mismatch')
            need(all((rows[k]['ids'][rows[k]['spans']['P'][0]]!=rows[l]['ids'][rows[l]['spans']['P'][0]])==m for k,l,m in zip(expected,actual,x)),'visible')
            count=16*(4 if part else 13)
            rep[f'h{j}_part{part}']=dict(cases=int(sum(x)),reads=int(count*sum(x)),n=N*count)
    for k,r in enumerate(rows):
        tab.append(dict(case=r['case_id'],noun=r['noun'],old=rows[k^2]['case_id'],expected=rows[k^6]['case_id']))
    for (title,x),(label,y) in zip(views05(np.load(sx.D/'scores.npz')),views05(np.load(bridge.D/'scores.npz'))):
        need(title==label,'views')
        for j,dose in enumerate(['direct','shared']):
            a=sx.cube(x[:,::2],j);v=y[:,16*j]-y[:,16*j+2]
            for h,name in [(2,'N'),(4,'S')]:
                t=a[h]-a[6];p=v;c=v[i^4]
                for u,fr in enumerate(FRAMES):
                    for tag,fn in [('single',lambda a:a),('common',pairmean)]:
                        key='_'.join([title,dose,fr,tag])
                        z=rep.setdefault(key,{})[name]=fit01(q,*[fn(one99(b,u)) for b in [t,p,c]])
                        z['good']=passed03(z)
                        out.append(dict(target=key,arm=name,R=z['R'][0],gain=z['gain'][0],good=z['good']))
    if first:cpu_log(D)('complete',1,1)
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
