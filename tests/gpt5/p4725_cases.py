"""Evidence for model knowledge vs candidate competition. Score labels only now."""
from p4725_score import *
def detail(tag):
    doc=read(R/f'{tag}.json');ds=doc['records'];rows=doc['rows']
    d=R/tag;base=np.load(d/'base.npy')
    y=np.load(d/'scores.npy').astype(float)
    preds=np.load(d/'forecast.npz')['h14']
    loc={(r['i'],r['form'],r['side'],r['fmt'],r['q']):i for i,r in enumerate(rows)}
    def tok(i,form,side):
        r=rows[loc[i,form,side,0,0]]
        return set(r['ids'][r['lo']:r['end']])
    def answer(i,form,side,f,q):
        j=loc[i,form,side,f,q]
        pool=ranges25[q]
        return vocab[pool[base[j,pool].argmax()]]
    def OK(i,form,side,f,q=0):
        return answer(i,form,side,f,q)in pairs[i]['pair'][side]['gold'][q*3]
    summary=[];stats={}
    for i,p in enumerate(pairs):
        yes=lambda form:sum(OK(i,form,j,f)for j in (0,1)for f in (0,1))
        rec=dict(pair=i,group=p['group'],latin=yes('n'),genus=yes('genus'),blank=yes('blank'))
        if p['dual']:
            rec.update(alias=yes('alias'),disjoint=all(not(tok(i,'n',j)&tok(i,'alias',j))for j in [0,1]))
            for j in [0,1]:
                rec['both'+str(j)]=all(OK(i,u,j,f)for u in ['n','alias']for f in [0,1])
                rec['except'+str(j)]=rec['both'+str(j)]and all(not OK(i,'genus',j,f)for f in [0,1])
                rec['genusRival'+str(j)]=rec['except'+str(j)]and all(answer(i,'genus',j,f,0)==p['pair'][1-j]['gold'][0][0]for f in [0,1])
        else:rec.update(season=sum(OK(i,'n',j,f,1)for j in [0,1]for f in [0,1]))
        summary.append(rec)
    for group in ['fresh','repeat','bridge']:
        z=[r for r in summary if r['group']==group]
        stats[group]=dict(pairs=len(z),**{k:sum(r[k]for r in z)for k in z[0]if k not in ['pair','group']},bothLatin=sum(r['latin']==4 for r in z),qualified=[r['pair']for r in z if r['latin']==4 and r.get('alias')==4])
    with (d/'cases.csv').open('w',newline='',encoding='utf-8-sig')as file:
        w=csv.writer(file);w.writerow(['row','pair','name','form','side','frame','task','gold','native','correct','runner','gap','pred','predGap','arm','new','predNew','flip','predFlip'])
        for i,r in enumerate(rows):
            j=r['side'];q=r['q'];a=r['i'];obj=pairs[a]['pair'][j];form=r['form']
            pool=ranges25[q];labels=obj['gold'][3*q]
            x=base[i,pool];b,c=x.argsort()[-2:]
            win=lambda v:vocab[pool[v.argmax()]]
            fields=[i,a,r['text'].splitlines()[2],form,j,r['fmt'],q,'/'.join(labels),win(x),win(x)in labels if labels else '',vocab[pool[b]],float(x[c]-x[b])]
            if i>=len(ds)*8:w.writerow(fields+['']*7);continue
            z=np.take(y[:,i//8,j,r['fmt'],q],pool,axis=-1)
            p=np.take(preds[:,i//8,j,r['fmt'],q],pool,axis=-1)
            b,c=sorted(p[0])[-2:]
            for k in range(2,6):
                w.writerow(fields+[win(p[0]),c-b,arms[k],win(z[k]),win(p[k]),win(z[k])!=win(z[0]),win(p[k])!=win(p[0])])
    write(d/'eligibility.json',serialize(dict(stats=stats,pairs=summary)))
    print(tag,stats['fresh'])
def joint():
    allr=[read(R/t/'eligibility.json')['pairs'] for t in MODELS]
    report={}
    for group in ['fresh','repeat','all']:
        rows=[r for r in zip(*allr)if r[0]['group']!='bridge' and (group=='all'or r[0]['group']==group)]
        no=[r[0]['pair']for r in rows if all(a['disjoint'] for a in r)]
        ok=[r[0]['pair']for r in rows if all(a['latin']==a['alias']==4 for a in r)]
        z=dict(pairs=len(rows),disjoint=no,all8=ok)
        for field in ['both','except','genusRival']:
            z[field]=[[r[0]['pair'],j]for r in rows for j in (0,1)if all(a[field+str(j)]for a in r)]
        report[group]=z
    write(R/'joint.json',report)
    print({k:len(v)if isinstance(v,list)else v for k,v in report['fresh'].items()})
if __name__=='__main__':
    for t in sys.argv[1:]or MODELS:detail(t)
    if not sys.argv[1:]:joint()
