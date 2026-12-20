"""P4489 scoring recovery, keep the original failed index and all tensors immutable."""
from p4489_small import *
import p4489_symmetric as sy
ROOT=BASE/'balanced';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='cc06f5dcf408a3be164a3ac5a3571f00ddb5ba3625f58374285f958801a51432'
L,idx,KINDS,WINDOWS,ARMS=sy.L,sy.idx,sy.KINDS,sy.WINDOWS,sy.ARMS
def prior():
    sy.prior()
    plan,q,s=sy.design()
    need(digest(plan)==digest(read(sy.ROOT/'plan.json'))==read(sy.PF)['plan_sha256'],'plan')
    ix=read(sy.D/'index.json')
    need(file_sha(sy.D/'index.json')==PAR and ix['state']=='failed' and 'UnboundLocalError' in ix['error']
         and ix['files']==src.inventory(sy.D) and s==read(sy.D/'selection.json'),'failed input')
    need('done 41/41' in (sy.D/'output.log').read_text(encoding='utf8').splitlines()[-1],'capture')
def design():
    _,q,s=sy.design()
    return protocol(__file__,'balanced','等强度双向扰动的冻结计分恢复',
      '原始数据采完后计分局部变量 b 遮蔽颜色模块。保留失败现场，原规则原分数读回。',
      '只改计分来源路径和局部变量名，复用双向扰动全部臂及原先指标。CPU 900s。',
      'Original symmetric preflight applies unchanged to frozen scores. Same material, doses, signs, controls, '
      'family resampling and thresholds. No model run. Both frames require single and interaction early '
      'net >=.02 lower>0, early-minus-late net >=.02 lower>0. CPU only, 72 MiB.',
      dict(capture=PAR,original=digest(s),arms=ARMS),['p4489_rank.py','p4489_effect.py','p4489_upstream.py','p4489_symmetric.py'])
def run(q,s):save(D/'source.json',dict(grid=digest(q),capture=PAR))
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    raw=np.load(sy.D/'scores.npy');orig=np.load(fact.D/'scores.npy')
    for k in ['base','self','v']:need(np.array_equal(raw[:,idx(k),:15],orig[:,fact.idx(k),:15]),'replay')
    y=center(raw);f=fam(q);votes=b.color(raw.reshape(-1,16),q).reshape(-1,L)
    answer={};tab=[];summary=[]
    for i,name in enumerate(['card','profile']):
        ix=slice(i*HOLD,(i+1)*HOLD)
        ref=y[ix,0]-y[ix,idx('v')]
        r={};answer[name]=r;vectors=[]
        for l,end in WINDOWS:
            suff=str(l)
            di={k:.5*(y[ix,idx(k+suff+'+')]-y[ix,idx(k+suff+'-')]) for k in KINDS}
            doses=sum(np.load(sy.D/f'dose{a}.npy').astype(float) for a in range(l,end))[i*85:(i+1)*85].sum(0)
            ds=np.sqrt(doses[:,0::2]/doses[:,1::2])
            need(np.isfinite(ds).all() and ds.min()>=.95 and ds.max()<=1.05,'dose')
            contrast=di['live']-di['wrong'];vectors.append(contrast)
            r[suff]=dict(dose=ds.tolist(),net=projection(ref,contrast,f),
                live=projection(ref,di['live'],f),wrong=projection(ref,di['wrong'],f),
                direct=stats(di['live'],di['direct'],di['wrong'],f))
            for k in KINDS:
                score0=projection(ref,di[k],f)
                summary.append(dict(frame=name,window=l,arm=k,record=score0['record'][0],interaction=score0['interaction'][0],
                    minus=int((votes[ix,idx(k+suff+'-')]!=votes[ix,0]).sum()),plus=int((votes[ix,idx(k+suff+'+')]!=votes[ix,0]).sum())))
        r['diff']=projection(ref,vectors[0]-vectors[1],f)
        r['passed']=all(z[0]>=.02 and z[1]>0 for u in [r['diff'],r['5']['net']] for z in u.values())
    for i,row in enumerate(q['cases'][DEV:]):
        tab.append(dict(case=row['case_id'],noun=row['noun'],part=row['field'],**{k:int(votes[i,j]) for j,k in enumerate(ARMS)}))
    return answer,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
