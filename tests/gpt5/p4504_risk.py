"""Disentangle lost positions and lost value groups at the same 54 failures."""
from p4504_base import *
ROOT=BASE/'risk';D=ROOT/'local';PF=ROOT/'preflight.json'
def prior():prior04()
def design():
    return plan04(__file__,'risk','首位54例分开补回位置与组别，并核验异名长度和固定信号',
      '简化路径的分歧主要来自部位词之后的内容缺失，或遗漏其余六组。固定信号后仍须检查 B28/B30 的物种特异减量。',
      '复用已保存的全值、两组、部位词、联合四格，分开统计补回、额外影响和跨精度同向。核对同名同部位、同物异名、同属错配与长度。',
      'Exposed. Conditional on exact 54/26 P4503 rows, repair = matched full winner. Overall endpoints '
      'need zero new errors. For mean B25 response compare across-name and wording versus matched congener '
      'and conditional pooled D vs unpooled, R>.50, .10 gain and lower>0 for alias and alternate wording '
      'on species and double both frames/precisions. Length and frozen mean inventory only. 4000 draws '
      'by family seed4475. CPU900s 72MiB.',dict(audit03=REF04))
def run(q,s):save99(D,q,REF04)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    f,g=risk04();mean=fixed(q);rows=testrows(q);m=masks04(q);tot={};tab=[];out=[]
    for k,v in m.items():
        tot[k]=dict(directed=int(v.sum()),bothNames=int(v.all((1,2)).sum()),anyName=int(v.any((1,2)).sum()))
    rep=dict(length=tot,meanShape=list(mean.shape))
    names=['V','pair','cue','cuePair']
    data=list(impact.topdata());_,_,x,ties=data[1];_,_,w,_=data[3]
    need(np.array_equal(f,x['V']!=x['cuePair']) and np.array_equal(g,f&(w['V']==x['V'])&(w['cuePair']==x['cuePair'])),'mismatch')
    item=set(r['case'] for r in lines(impact.D) if r['case'].startswith('native_pooled_') and r['cuePair']!=r['V'])
    need(item=={'native_pooled_'+r['case_id'] for i,r in enumerate(rows) if f[i]},'cases')
    rep['ties']={k:ties[k] for k in names}
    for key,mask in [('all',f),('repeat',g)]:
        a=x['pair']==x['V'];b=x['cue']==x['V']
        rep[key]=dict(n=int(mask.sum()),suffixOnly=int((mask&a&~b).sum()),groupsOnly=int((mask&~a&b).sum()),
                      either=int((mask&b&a).sum()),neither=int((mask&~b&~a).sum()))
    rep['new']={k:int((~f&(x[k]!=x['V'])).sum()) for k in ['pair','cue']}
    for i,r in enumerate(rows):
        tab.append(dict(case=r['case_id'],noun=r['noun'],bad=bool(f[i]),repeat=bool(g[i]),**{k:int(x[k][i]) for k in names}))
    for mode in ['native','tail32']:
        for pool in [False,True]:
            a=ten(center(read03(mode,pool)));y=a[:,0]-a[:,1]
            ix=np.arange(N)
            for name,t in strata04(q,y):
                j=0 if name.startswith('card') else 1;k=name.split('_')[1]
                block=mode+'_'+('pooled' if pool else 'direct')+'_'+name
                r=rep[block]={}
                for label,ia,ib in [('alias',ix^1,ix^3),('wording',(ix+680)%N,((ix+680)%N)^2)]:
                    z=r[label]=fit01(q,t,segment(y[ia],j,k),segment(y[ib],j,k))
                    z['qualified']=passed03(z)
                    out.append(dict(target=block,arm=label,R=z['R'][0],control=z['simple'][0],passed=z['qualified']))
    if first:cpu_log(D)('done',1,1)
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
