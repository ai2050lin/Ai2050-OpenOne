"""Post-hoc stress check. Force exact output match and no shared name pieces."""
from p4786_stats import *
def analyze(tag):
    p,doc,raw,top,ok,q,L=check(tag);tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    g=read(atlas/(tag+'.json'));cases=[]
    def pieces(i):
        r=doc['rows'][i];return {r['ids'][j] for j in r['N']}
    for i in idx[novel&second&q&(col('alias')>=0)]:
        r=rows[i];a=r['alias'];b=r['same']
        if b<0 or not q[a] or not q[b]:continue
        sameFirst=bool(top[0,i]==top[0,a]==top[0,b]);distinct=not (pieces(i)&pieces(a) or pieces(i)&pieces(b) or pieces(a)&pieces(b))
        d=dict(id=int(i),task=r['task'],name=r['name'],alias=rows[a]['name'],wrong=rows[b]['name'],wrongId=b,aliasId=a,identical=sameFirst,
               piecesDistinct=distinct,adv=float(L[9,i]-L[7,i]),cos={})
        for j in read(p/'audit.json')['points']:
            x=np.load(p/f'h{j}.npy',mmap_mode='r')[0,[i,a,b]]
            x=x/np.linalg.norm(x,axis=1,keepdims=True)
            d['cos'][str(j)]=list(map(float,x[1:]@x[0]))
        cases.append(d)
    # What does the effect depend on? Are "other" and "same" really distinct?
    trials=[]
    for a in range(3):
        ix=idx[novel&second&q&(task==a)]
        sm=col('same');df=col('different')
        j=ix[(sm[ix]>=0)&(df[ix]>=0)&q[sm[ix]]&q[df[ix]]&(top[0,ix]==top[0,sm[ix]])&(top[0,ix]!=top[0,df[ix]])&(top[0,ix]==top[0,ix^1])]
        trials.append(dict(task=a,n=len(j),ids=j.tolist(),reformMinusSame=mean(L[6,j]-L[7,j]),sameMinusDifferent=mean(L[7,j]-L[8,j]),reformMinusDifferent=mean(L[6,j]-L[8,j])))
    write(p/'restricted.json',dict(identities=cases,matched=trials))
    return cases,trials
if __name__=='__main__':
    report=['# 同一首选词的跨名称探索','','本表为事后复核。要求接收题、别名、同值异物的各自两问均首词命中。三方实际首词相同与物名分词集合两两无重叠另列。这里的词片不含问句其余词。词片不重叠仍可能拼写接近。错物可能是上位概念，例如 camera 对 camcorder。','',
      '|模型|行|受体|别名|同值异物|同首词|无共片|别名减错物 nat|','|---|---|---|---|---|---|---|---:|']
    for tag in MODELS:
        a,b=analyze(tag)
        for r in a:
            report.append('|'+tag+'|'+'|'.join(str(r[k])for k in ['id','name','alias','wrong','identical','piecesDistinct'])+f"|{r['adv']:+.4f}|")
        print(tag,[(v['name'],round(v['adv'],4))for v in a if v['identical']and v['piecesDistinct']])
        print([(v['n'],v['reformMinusSame'],v['sameMinusDifferent'])for v in b])
    report+=['','## 匹配原首选词再比较','','要求同物两问与同值错物供体的自然首选相同，异值供体首选不同，三对象均双问命中。两列都是同一批接收题，无供体的题不进入均值。未配平类别、字长、置信度与激活幅度，结果仅探索。','',
      '|模型|属性|题数|同物换问减同值错物 nat|同值错物减异值错物 nat|','|---|---|---:|---:|---:|']
    for tag in MODELS:
        for a in read(R/tag/'restricted.json')['matched']:
            if a['n']:report.append(f"|{tag}|{names[a['task']]}|{a['n']}|{a['reformMinusSame']:+.4f}|{a['sameMinusDifferent']:+.4f}|")
    (R/'transfer.md').write_text('\n'.join(report)+'\n','utf8')
