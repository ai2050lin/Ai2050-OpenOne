"""Downstream effects on B34 U9998. No claim that this unit mediates the final output."""
from p4506_base import *
import p4506_replay as rr,p4506_suffix as sv
ROOT=BASE/'unit';D=ROOT/'local'
PAR='ee1b14bb30134a2c4e5827017a7745c395718bf2177577d3d0084ee637a4abe3'
SUB='51551eae79f1e9734ee187fc8bf5d066214d90980e6791b0fa71f8cbf74658b3'
def prior():
    prior06()
    for m,h in [(rr,PAR),(sv,SUB)]:
        need(file_sha(m.D/'index.json')==h and read(m.D/'index.json')['files']==src.inventory(m.D) and
             m.design()[0]==read(m.ROOT/'offline_plan.json'),'parent')
def design():
    return plan06(__file__,'unit','B34 第 9998 单元是否接收到双头及部位值的物种效应',
        '若双色读取头与后文部位的局部干预也影响 B34 的 9998 乘积，双头对四头、部位或早段对完整后文 V 的效应应在该单元上有较高恢复。',
        '复用原生门乘积。测量改变上游对单元的下游作用。另以同一组上游变化比较十一色和去白十色，记录 B23 截点与各次交换分差。不得推断该单元中介比例或必要性。',
        'Exposed. No new model call. Primary: two pins vs four, adjacent pair control. Secondary: part vs rest and B23-27 vs B28-39 in suffix V, each vs NV-N. R>.5 signed lower>.5 gain>=.1 lower>0 for unit on single and double in both frames. Compare centered BF16 10/11 colors. 4000 family draws seed4475. CPU900s 72MiB.',
        dict(replay=PAR,suffix=SUB),['p4506_'+k+'.py' for k in ['terminal','entry','replay','value','suffix']])
def run(q,s):save99(D,q,PAR)
def arrays(m):
    u=f64(np.load(m.D/'unit.npy'))[:,:,None]
    y=center(np.load(m.D/'scores.npz')['native'])
    return dict(unit=u,ten=ten(y),eleven=y)
def card(q,m):
    x=np.load(m.D/'scores.npz')['native'][:,:,:11];c=q['design']['colors']
    u=f64(np.load(m.D/'unit.npy'));top=x.argmax(2);yg=x[:,:,c.index('purple')]-x[:,:,c.index('blue')]
    return top,yg,u
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    a,b0=arrays(rr),arrays(sv)
    rep={};out=[];tab=[]
    for k in a:
        x=a[k];y=b0[k]
        for j,fr in enumerate(FRAMES):
            for tag in ['single','double']:
                key=k+'_'+fr+'_'+tag;r=rep[key]={}
                for name,w,base,target,p,c in [('heads',x,16,31,21,26),('part',y,1,2,20,21),('early',y,1,2,22,29),
                    ('h28',x,16,31,17,18),('h30',x,16,31,20,24)]:
                    t,pred,ctrl=[segment(w[:,i]-w[:,base],j,tag) for i in (target,p,c)]
                    z=r[name]=fit01(q,t,pred,ctrl)
                    z.update(qualified=passed03(z),rms=float(np.mean(t*t)**.5),predRms=float(np.mean(pred*pred)**.5))
                    out.append(dict(target=key,arm=name,R=z['R'][0],gain=z['gain'][0],passed=z['qualified']))
    top,gap,u=card(q,rr);colors=q['design']['colors']
    for i,r in enumerate(testrows(q)):
        z=dict(case=r['case_id'],name=r['noun'],peer=testrows(q)[i^2]['noun'])
        for j in [*range(10),14,15,16,17,20,21,26,31]:
            name=rr.tr.NAMES[j]
            z[name]=colors[int(top[i,j])];z[name+'_purple_blue']=float(gap[i,j]);z[name+'_U']=float(u[i,j])
        tab.append(z)
    if first:cpu_log(D)('complete',1,1)
    return rep,tab,out
if __name__=='__main__':launch06(ROOT,design,run,score,prior,False)
