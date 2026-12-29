"""Explicit denominator and per-model answer strings for future behavior calibration."""
from p4723_score import *
def main():
    check_write(R,1<<27)
    allrows={}
    for t in MODELS:
        rows=read(R/f'{t}.json')['rows']
        a={}
        for line in (R/t/'case_results.jsonl').read_text().splitlines():
            v=json.loads(line);r=rows[v['row']]
            if r['form']not in ('name','alias'):continue
            a[r['i'],r['a'],r['form'],r['j'],r['f']]=v['pred']
        allrows[t]=a
    complete=[];report=collections.Counter()
    with (R/'eligibility.csv').open('w',newline='')as f:
        c=csv.writer(f)
        c.writerow(['pair','panel','attribute','first','second','alias_first','alias_second','gold_first','gold_second','distinct',*[t+'_'+n for t in MODELS for n in ('name','alias','both_names_pass')],'all_latin','all_dual'])
        for i,p in enumerate(pairs):
            x,y=p['pair']
            for b in range(4):
                a,d=x['gold'][b],y['gold'][b]
                if not a or not d:continue
                diff=not bool(set(a)&set(d))
                row=[i,p['role'],T[b],x['n'],y['n'],x['alias'],y['alias'],'/'.join(a),'/'.join(d),int(diff)]
                names=[];dual=[]
                for t,v in allrows.items():
                    flags=[]
                    for form in ('name','alias'):
                        if form=='alias' and not p['dual']:
                            row.append('');continue
                        pred=[v[i,b,form,j,h]for j in [0,1]for h in [0,1]]
                        row.append(' '.join(pred))
                        flags.append(all(q in g for q,g in zip(pred,[a,a,d,d])))
                    names.append(flags[0]);dual.append(all(flags)if p['dual']else None)
                    row.append(dual[-1])
                c.writerow(row+[all(names),all(dual)if p['dual']else None])
                if diff:
                    report[p['role'],T[b],'Latin']+=int(all(names))
                    if p['dual']:report[p['role'],T[b],'Dual']+=int(all(dual))
                    if all(names):complete.append((i,T[b],all(dual)))
    print(report,complete)
if __name__=='__main__':main()
