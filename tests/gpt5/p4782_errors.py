"""Secondary error and head combination audit. Fixed taxonomy, exploratory only."""
from p4782_stats import *
import p4782_stats as d
def main0():
    d.load();records=[];interactions=[]
    for kind,word in [('word',True),('code',False)]:
        for demo in (1,0):
            group=('demo_'if demo else 'bare_')+kind
            ix=a[d.valid&(examples==demo)&((fmt<2)==word)]
            for arm in arms:
                h=j(arm)
                if not demo and h>=j('erase24'):continue
                choice=d.ids[:,h,0]
                want=choice==tokens[idx]
                flip=choice==tokens[idx^1]
                case=choice==tokens[idx^2]if word else np.zeros(N,bool)
                both=choice==tokens[idx^3]if word else np.zeros(N,bool)
                other=~(want|flip|case|both)
                for base in ['all','clean','off']:
                    q=ix if base=='all'else ix[d.hit[ix,j(base)]]
                    r=dict(group=group,base=base,arm=arm,n=len(q))
                    r.update({k:int(x[q].sum())for k,x in zip(('correct','rival','case','both','other'),(want,flip,case,both,other))})
                    assert sum(list(r.values())[4:])==len(q)
                    records.append(r)
            if demo:
                for test,start in [('cross','clean'),('lock','off'),('erase','clean')]:
                    for name,y in [('ruleMargin',d.main),('strict',d.hit.astype(float))]+([('topicMargin',d.sem)]if word else []):
                        diff=y[:,j(test+'pair')]+y[:,j(start)]-y[:,j(test+'24')]-y[:,j(test+'27')]
                        est,lo,hi=ci(diff,ix)
                        interactions.append(dict(group=group,test=test,metric=name,estimate=est,lo=lo,hi=hi))
    table('errors.csv',records);table('interactions.csv',interactions)
if __name__=='__main__':main0()
