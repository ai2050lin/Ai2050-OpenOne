"""Post-hoc dissection of P4466 failures, no refitting, no new inference."""
import p4466_run as b,p4466_project as p
from p4466_run import BASE,HERE,src,need,np,read,save,file_sha,subjects,Path
ROOT=BASE/'neighbors'
PF=ROOT/'preflight.json'
D=ROOT/'local'
RULE=('Descriptive inspection after seeing ILCO versus ILVO. No new generalization claim. '
 'Reuse merged common and aliases, compare maximum norm in other species, same requested field, '
 'separately common or scientific (four forms/order rows), over 79 omitted species per target. '
 'Never compare against species used to fit guards. Define lexical overlap as any exact noun token '
 'shared with either fitted target name (common-only for Common), no surrounding marker. '
 'Report same genus x lexical overlap strata and examples. For each direction matched median '
 'differences within stratum, and worst case among 79 other species using both names. Report '
 'top 8 of 79 by max Jaccard token overlap then row number, compare same-genus first then '
 'Jaccard. No color or model response for ranking. Peak-hit is descriptive, no independence '
 'or mechanism claim, absolute magnitudes not edited answers. CPU, disk 1GiB, time 300s.')
def design():
    return b.make(__file__,[HERE/'p4466_project.py'],'P4466 同属或名称重叠能否定位未保护物种的最大误伤',
        '未用于约束的近名物种可能比同色配对受到更大的局部扰动。','同部位同名称类型逐方向对比属与物名共享词元，查找最大受扰物种。',
        RULE,'neighbors','Re-aggregation only, no model or answer selection.',
        dict(parent_project='dc80dde98e48021f65c7dbbe88476e3b7f1e5a3aa16e3bf8c8fd2f16655019d2',verification=REF))
def prior():
    need(file_sha(BASE/'verification.json')==REF,'audit')
    b.prior(p)
    need(read(BASE/'verification.json')['runs']['project']['index']==file_sha(p.D/'index.json')==
         'dc80dde98e48021f65c7dbbe88476e3b7f1e5a3aa16e3bf8c8fd2f16655019d2','origin')
def compute(q,s):save(D/'used.json',dict(project=file_sha(p.D/'merged.npz')))
def tokens(row):return {row['ids'][j] for j in row['spans']['N']}
def sim(words,candidates):return max(len(words&v)/len(words|v) for v in candidates)
def compare(q,s,v,arm):
    rows=q['cases'];detail=[];worst=[]
    for n,i in enumerate(s['endpoints']):
        x=rows[i]
        queries=[tokens(rows[j]) for j in subjects(i) if rows[j]['form']==0 and
                 (arm=='aliases' or rows[j]['name']=='common')]
        others=[j for j in range(i%2,2048,16) if rows[j]['family'] in s['families'] and i!=j]
        need(len(others)==79,'holdout')
        peer=s['endpoints'][n^1]
        heap=[]
        for j in others:
            y=rows[j];full=subjects(j)
            block=[]
            for role,indices in [('common',full[:4]),('scientific',full[4:])]:
                scores=v[n,indices,1]
                r=int(indices[scores.argmax()])
                wordsets=[tokens(rows[u]) for u in indices]
                need(all(u==wordsets[0] for u in wordsets),'token consistency')
                jacc=sim(wordsets[0],queries)
                block.append(dict(case_id=x['case_id']+'|'+arm+'|'+y['symbol']+'|'+role,arm=arm,
                    source=x['symbol'],index=i,field=x['field'],role=role,dest=y['symbol'],dest_index=j,
                    noun=rows[r]['noun'],genus=y['genus']==x['genus'],family=y['family']==x['family'],
                    overlap=jacc>0,jaccard=jacc,peer=j==peer,hit_row=r,peak=float(scores.max()),
                    other_field=float(v[n,indices^1,1].max()),same_label=y['gold']==x['gold']))
            detail+=block
            best=max(block,key=lambda z:z['peak'])
            heap.append(dict(best,lex=max(z['jaccard'] for z in block)))
        top=max(heap,key=lambda z:z['peak'])
        by_j=sorted(heap,key=lambda z:-z['lex'])
        by_g=sorted(heap,key=lambda z:(-int(z['genus']),-z['lex']))
        worst.append(dict(top,lex_rank=by_j.index(top)+1,genus_rank=by_g.index(top)+1,
                    peer_peak=next(z['peak'] for z in heap if z['peer']),target_min=float(v[n,subjects(i),0].min())))
    return detail,worst
REF='9916724abcd562368b0b428f7ae1133eba85c632aae267f110e40762b8bd88d0'
def score(q,s,first):
    need(read(D/'used.json')['project']==file_sha(p.D/'merged.npz'),'readout')
    summary={};table=[];worst=[]
    with np.load(p.D/'merged.npz') as measurements:
        for arm in ['common','aliases']:
            rows,top=compare(q,s,measurements[arm],arm)
            table+=rows;worst+=top
            out=dict(same_genus=sum(r['genus'] for r in top),overlap=sum(r['overlap'] for r in top),
                scientific=sum(r['role']=='scientific' for r in top),same_field_label=sum(r['same_label'] for r in top),
                same_family=sum(r['family'] for r in top),peer=sum(r['peer'] for r in top),
                lex8=sum(r['lex_rank']<=8 for r in top),genus8=sum(r['genus_rank']<=8 for r in top),
                peak_above_target=sum(r['peak']>r['target_min'] for r in top))
            for role in ('common','scientific'):
                grouped={}
                for r in rows:
                    if r['role']==role:grouped.setdefault((r['index'],r['genus'],r['overlap']),[]).append(r['peak'])
                for genus in (0,1):
                    for overlap in (0,1):
                        groups=[grouped.get((i,genus,overlap),[]) for i in s['endpoints']]
                        vals=[np.median(g) for g in groups if g]
                        out[role+str(genus)+str(overlap)]=dict(n=sum(map(len,groups)),directions=len(vals),
                            median=float(np.median(vals)) if vals else None)
                for label,x,y in [('genus',(1,1),(0,1)),('lex',(0,1),(0,0)),('genus_no_lex',(1,0),(0,0))]:
                    diffs=[np.median(grouped[(i,*x)])-np.median(grouped[(i,*y)]) for i in s['endpoints']
                           if (i,*x) in grouped and (i,*y) in grouped]
                    out[role+'_'+label]=dict(n=len(diffs),positive=int(sum(x>0 for x in diffs)),
                       median=float(np.median(diffs)) if diffs else None)
            summary[arm]=out
    return dict(scope='Post-hoc association, no new evidence of model behavior.',results=summary),table,worst
if __name__=='__main__':b.execute(src.arguments(),ROOT,design,compute,score,prior)
