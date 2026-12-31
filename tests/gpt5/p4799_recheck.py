"""Correct active control increment. Rebuild all per-case records."""
from p4799_review import main as refresh
from p4799_stats import *
def main():
    verify(R/'adjust.json')
    b=checked('base');w=checked('adjust');d=read(R/'test.json');s=read(R/'stats.json')
    tr=np.load(R/'adjust/trace.npz');nm=tr['norm36']
    g=collections.defaultdict(dict);data=[]
    with (R/'case_results.jsonl').open('a',encoding='utf8')as f:
        for idx,x in enumerate(w):
            i=x['seq'];c=x['case'];k=x['arm'];a=d['rows'][i]
            z,_,state=parse(x['text'],x['stop']);one=z[0]if state=='single'else None
            if k=='natural':assert x['tokens']==b[i]['tokens']
            goal=float(nm[g[c]['keep0']['idx'],1])if k.startswith('plus')else None
            ctrl=d['groups']['36']['ctrl'][int(k[4:])]if goal is not None else None
            change=float(nm[idx,2])
            out=dict(**a,case=c,arm=k,idx=idx,answer=x['text'],color=one,state=state,held=one==a['label'],strict=eligible(dict(x,state=state,colors=z,label=a['label'],at=0 if parse(x['lead'],'')[0]else -1)),exact=x['tokens']==b[i]['tokens'],transfer=False,margin=x['margin'],dm=x['margin']-g[c].get('natural',{'margin':x['margin']})['margin'],unit=ctrl,goal=goal,change=change,err=abs(change/goal-1)if goal else 0)
            f.write(json.dumps(dict(stage='adjust',trace=x,**out),ensure_ascii=False)+'\n')
            g[c][k]=out;data.append(out)
    table('adjust',data)
    sums=[dict(panel=l,arm=k,unit=g[0][k]['unit'],**score(g,cs,k)) for l,cs in s['groups'].items()for k in g[0]]
    table('adjust_effects',sums)
    err=max(y['err']for y in data);print('max err',err)
    print([(x['unit'],x['saved'],x['newLoss'])for x in sums if x['panel']=='different'])
    assert err<.0001
if __name__=='__main__':refresh();main()
