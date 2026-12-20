"""Which prespecified B34 products address a single field under unseen names and rewording?"""
import p4466_run as b
from p4466_run import (k,BASE,make,execute,np,f64,read,save,need,src,u,NINE,subjects,partitions,Path,host,
  HERE,parent,prev,r,file_sha,check_write,HUES,digest,rms)
ROOT=BASE/'address'
D=ROOT/'local'
PLAN=ROOT/'plan.json'
PF=ROOT/'preflight.json'
MODES=['one','two','eight']
METHODS=['constant','unit','nine','mean','random512','dense','path']
LAM=1e-5
RULE=('Local response only. Same 46 targets as P4464 formed into 23 directed pairs, no sample replacement. '
 'No editing outcomes, older observations exposed. Simulate a rank-one change u a^T in B34 down-projection. '
 'Fit independently for each target. No inference routing. New colour purple for both, represented by one '
 'fixed direction, not assumed to change an answer. Scalar response is a^T z. '
 'One: fit both orders form0 COMMON NAME ONLY, Two: form0 both aliases, Eight: all 8. '
 'Protect own other field in same fitted forms and names and non-endpoint families. Exclude all '
 'target families from shared guards, exclude form1 from entire solver except Eight. '
 'Fit positives to >=1, minimize lambda ||a||^2 + ||P a||^2; lambda=1e-5 times mean squared '
 'final guard norm per support. Compare constant global 1, unit9998 mean scaled, nine, mean target '
 'normalized to mean response, random512 seed4466, full dense with final guards, full path with '
 'extra prefix keys at name end, field end, following newline and penultimate on training questions. '
 'No target from held answers used. Primary path One, diagnostic Two and Eight. '
 'Separate all-exposed interpolation using all 2048 final product rows, minimum norm exact T=1 others=0, '
 'including peers. Not a candidate. Raw activation values, no fitted thresholds. '
 'Report signed weakest across all 8 including held-out names; mark success if >=.5 and peak absolute '
 'interference <=.10 of weakest target on ALL other finals and ALL nonfinal valid positions '
 'including own and held peers. Report training, sibling and peer separately. '
 'Joint success requires both directions. >=half pairs required even for development, 23 dependent '
 'pairs below 32 disjoint-family threshold, no promotion. GPU FP64 algebra only on saved unedited '
 'native values, CPU KKT residuals, disk 3GiB, GPU>=8GiB host>=7GiB, 1800s.')
def design():
    return make(__file__,[HERE/'p4466_solve.py',HERE/'p4466_measure.py'],'P4466 B34 多列秩一局部地址，未用别名、新句式与非末位保护',
        '基于俗名两问和保护样本的局部联合写入可跨别名和句式并隔离全位置。','正例下限与保护组正则最小二乘，按地址权限分层，全部位置另算最大值。',
        RULE,'address','Frozen native product vectors. Algebra only, all exposed interpolation separate.',
        dict(arms=METHODS,modes=MODES,lambda_ratio=LAM),True)
def loggers(d,secs):
    import torch as t,psutil,time
    import p4440_order as old
    old.t=t
    t.manual_seed(4466);t.set_float32_matmul_precision('highest')
    start=time.monotonic()
    def log(step,i,n):
        sec=time.monotonic()-start
        msg=(f'{parent.now()} {step} {i}/{n} elapsed_s={sec:.2f} ETA_s={round(sec*(n-i)/i,2) if i else None} '
             f'allocated_MiB={t.cuda.memory_allocated()/2**20:.1f} peak_MiB={t.cuda.max_memory_allocated()/2**20:.1f} '
             f'free_MiB={t.cuda.mem_get_info()[0]/2**20:.1f} shared_MiB={old.shared()} peak_host_MiB={psutil.Process().memory_info().peak_wset/2**20:.1f}')
        print(msg,flush=True)
        with (d/'output.log').open('a',encoding='utf8') as f:print(msg,file=f,flush=True)
        need(sec<secs and t.cuda.mem_get_info()[0]>2**30 and min(parent.ram())>2**30,'resources or duration')
        check_write(d,2**30)
    need(t.cuda.mem_get_info()[0]>=8*2**30 and min(parent.ram())>=7*2**30,'resource limit')
    log('start',0,1)
    save(d/'runtime.json',dict(runtime=b.runtime_identity(),machine=t.cuda.get_device_name(),plan=file_sha(d.parent/'plan.json'),
        receipt=file_sha(d.parent/'preflight.json'),seed=4466))
    return log
def inputs():
    import torch as t
    before=t.from_numpy(np.array(k.prefix())).view(t.bfloat16).cuda()
    final=t.from_numpy(u.source('B34','product')).view(t.bfloat16).cuda()
    return t.cat([final,before])
def extra(q,ix,ids):
    collect=[]
    for i in ids:
        row=q['cases'][i];shift=64-len(row['ids'])
        collect.extend(ix[i,[shift+p for p in row['pos'][:3]]+[62]].tolist())
    need(min(collect)>=0,'valid prefix')
    return np.unique(collect)+2048
def pools(q,s,mode,path,ix):
    shared=np.array([i for i in s['guards'] if mode=='eight' or q['cases'][i]['form']==0])
    P=np.r_[shared,extra(q,ix,shared)] if path else shared
    blocks=[]
    for i in s['endpoints']:
        pos,neg=partitions(i,mode)
        if path:neg=np.r_[neg,np.setdiff1d(extra(q,ix,np.r_[pos,neg]),P)]
        blocks.append((pos,neg))
    return shared,P,blocks
def main(args):
    import p4466_solve as sol,p4466_measure as ev
    execute(args,ROOT,design,sol.run,ev.score,gpu=True,gib=3)
if __name__=='__main__':main(src.arguments())
