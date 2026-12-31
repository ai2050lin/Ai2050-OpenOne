from p4799_stats import *
def main():
    verify(R/'post.json')
    d,b,v,g,rs=prepare_stats();gs=groups(g)
    w=checked('follow')
    with np.load(R/'follow/trace.npz') as f:
        t={k:f[k] for k in ('nodes36','attention','equal','gateErr')}
    h=collections.defaultdict(dict);data=[];repeat=[]
    with (R/'case_results.jsonl').open('a',encoding='utf8')as f:
        for idx,x in enumerate(w):
            i=x['seq'];c=x['case'];k=x['arm'];a=d['rows'][i]
            z,_,state=parse(x['text'],x['stop']);one=z[0]if state=='single'else None
            if k in g[c]:
                oldx=g[c][k]
                repeat.append(dict(case=c,arm=k,delta=x['margin']-oldx['margin'],same=x['tokens']==v[oldx['idx']]['tokens']))
                if k=='natural':assert repeat[-1]['same']
            sd=k.startswith(('only','skip'))or k.endswith(('SD','Vsd'))
            ss=k.startswith('same')or k.endswith(('SS','Vss'))
            donor=d['info'][c]['sd'if sd else 'ss'] if ss or sd else None
            out=dict(**a,case=c,arm=k,idx=idx,answer=x['text'],color=one,state=state,held=one==a['label'],strict=eligible(dict(x,state=state,colors=z,label=a['label'],at=0 if parse(x['lead'],'')[0]else -1)),
                     exact=x['tokens']==b[i]['tokens'],donor=donor,transfer=bool(sd and one==b[donor]['label']),margin=x['margin'],dm=x['margin']-h[c].get('natural',{'margin':x['margin']})['margin'],
                     gate=float(t['nodes36'][idx,0,0]),up=float(t['nodes36'][idx,1,0]),z=float(t['nodes36'][idx,2,0]),setZ=float(t['nodes36'][idx,3,0]))
            f.write(json.dumps(dict(stage='follow',trace=x,**out),ensure_ascii=False)+'\n')
            h[c][k]=out;data.append(out)
    table('recheck',repeat);table('follow',data)
    keys=list(dict.fromkeys(x['arm']for x in data))
    sums=[]
    for label,cs in gs.items():
        for k in keys:
            base='intactVsd'if k.startswith('skip') or k in ('keepSD','removeSD','fixSD')else 'noName'if k in ('noName0','noNameOff0')else 'off'
            ix=[c for c in cs if k in h[c]]
            q=score(h,ix,k,base)
            sums.append(dict(panel=label,arm=k,base=base,**q,absDz=avg([abs(h[c][k]['z']-h[c]['natural']['z'])for c in ix]),absDgate=avg([abs(h[c][k]['gate']-h[c]['natural']['gate'])for c in ix]),absDup=avg([abs(h[c][k]['up']-h[c]['natural']['up'])for c in ix])))
    table('follow_effects',sums)
    rows=[]
    for c in gs['different']:
        if not g[c]['off']['held']or (g[c]['natural']['matched'] and not h[c]['intactVsd']['held']):
            row=dict(case=c,name=b[h[c]['natural']['seq']]['name'],slot=h[c]['natural']['slot'],family=h[c]['natural']['family'])
            for arm in ['natural','off','unit0','keep0','keepMean','keepWrong','keepFlip','keepCtrl','keepOther','no0B38','intactVss','intactVsd','keepSD','fixSD']+['skip'+str(j)for j in range(26,36)]:
                if arm in h[c]:row[arm]=h[c][arm]['answer'].strip()
            rows.append(row)
    table('exceptions',rows)
    checks={k:float(t[k])for k in ('attention','equal','gateErr')}
    q=dict(n=len(w),checks=checks,rep=len(repeat),diff=sum(not a['same']for a in repeat),maxDelta=max(abs(a['delta'])for a in repeat))
    write(R/'follow.json',q);print(q)
if __name__=='__main__':main()
