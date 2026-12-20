"""Preregister a direct test of the early/part intersection and a same-name-type wrong-species control."""
from p4506_base import *
import p4506_intersection as ex,p4506_entry as e,p4506_suffix as sv
ROOT=BASE/'cross';D=ROOT/'local'
PAR='51551eae79f1e9734ee187fc8bf5d066214d90980e6791b0fa71f8cbf74658b3'
def prior():
    prior06()
    need(file_sha(sv.D/'index.json')==PAR and src.inventory(sv.D)==read(sv.D/'index.json')['files'] and
         sv.design()[0]==read(sv.ROOT/'offline_plan.json'),'parent')
def design():
    return plan06(__file__,'cross','B23–27 与部位词的交集是否直接传递物种差异',
        '若两个边际恢复来自同一位置与同一时段，直接交集应优于其余三个区域的合并。若可跨名称寻址，同种异名应比同属错配更接近该交集效果。',
        '复用 suffix 材料。只变后文 V。部位及其余位置交叉 B23–27 和 B28–39 共 16 组合，各单层和 G36 对照。固定 N、接收末位、后文 K 和其他位置，给交集、完整部位、全部后文换同种和错种的另一名称。',
        'Follow-up on exposed marginals. Natural/N/NV/C/early/part/complements match suffix first15 and U9998 exactly, FP32 tail <1e-4. '
        'Primary intersection and last marginal against NV-N each require R>.5 signed lower>.5, gain>=.1 lower>0 vs complementary union and zero respectively. '
        'Individual layers and early G36 exploratory. Alias gate separately for early part, all part and all suffix. Require four/4 smaller errors of flower minus fruit (>=43/85 genera, >=11/21 stable), '
        'pooled error reduction >=.1 lower>0 vs wrong; additionally recover change vs N for single and double R>.5 signed lower>.5 gain>=.1 lower>0 vs wrong. '
        'Ten and eleven, native and tail, both frames. 4000 family draws seed4475. Exactness zero top mismatches. CUDA2700s 72MiB.',
        dict(parent=PAR,arms=ex.NAMES,parts=['early P','early rest','later P','later rest'],alias=[1,3]),
        ['p4506_terminal.py','p4506_entry.py','p4506_value.py','p4506_suffix.py','p4506_intersection.py'],True)
def run(q,s):save99(D,q,PAR);ex.trace(D,q)
def checks(q):
    data=np.load(D/'sources.npz');a,b0=ex.val.layout(q)
    need(np.array_equal(data['cut'],a) and np.array_equal(data['part'],b0),'positions')
    need(np.array_equal(data['scheme'],np.stack([ex.masks(l) for l in range(23,40)])),'source')
    return en.match(D,[(sv.D,[(0,0),(1,1),(2,2),(3,3),(4,1),(7,22),(9,20),(14,21),(16,29),(19,2)])])
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rep=dict(anchor=checks(q));out=[];data=np.load(D/'scores.npz')
    rep['top'],tab=e.outcome(q,D,ex.NAMES,1)
    for mode in ['native','tail32']:
        x=data[mode][:,:,:11].argmax(-1)
        for i,name in enumerate(ex.NAMES):
            rep['top'][mode][name]['vsNV']=int((x[:,i]!=x[:,2]).sum())
    for title,y in views05(data):
        for j,fr in enumerate(FRAMES):
            alias=rep[title+'_'+fr+'_alias']={}
            srcs=[('early',5,25),('part',9,27),('suffix',2,29)]
            for k,h,i in srcs:alias[k]=e.alias06(q,y[:,h],j,y[:,i],y[:,i+1])
            for tag in ['single','double']:
                key=title+'_'+fr+'_'+tag;r=rep[key]={}
                v=[segment(y[:,i]-y[:,1],j,tag) for i in range(32)]
                t=v[2];zero=np.zeros_like(t)
                for f,name in [(1,'earlyP'),(2,'earlyRest'),(4,'laterP'),(8,'laterRest')]:
                    z=r[name]=e.cell(q,t,v[4+f],v[19-f])
                    z['last']=e.cell(q,t,t-v[19-f],zero)
                    z['pass']=bool(z['pass'] and z['last']['pass'])
                for k,h,i in srcs:
                    z=r['alias_'+k]=e.cell(q,v[h],v[i],v[i+1])
                    z['pass']=bool(z['pass'] and alias[k]['passed'])
                for i in [20,21,22,23,24,31]:r[ex.NAMES[i]]=e.cell(q,v[5],v[i],zero)
                r['sum5']=e.cell(q,v[5],sum(v[20:25]),zero)
                r['sum4']=e.cell(q,t,sum(v[4+f] for f in [1,2,4,8]),zero)
                for k,z in r.items():out.append(dict(target=key,arm=k,R=z['R'][0],lower=z['R'][1],gain=z['gain'][0],passed=z['pass']))
    if first:cpu_log(D)('complete',1,1)
    return rep,tab,out
if __name__=='__main__':launch06(ROOT,design,run,score,prior,True)
