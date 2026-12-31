"""Contrast same spelling in two natural contexts and retain counterexamples and rivals."""
from p4789_results import *
def details(tag):
    p=R/tag;g=grid(records(tag));stats=read(p/'stats.json')
    small=[];out=[];limits={}
    for f in [0,1]:
        ids=stats['fresh']['matched'];pair=stats['poly']['pairs'];examples=[]
        for i in range(len(rows)):
            r=rows[i];a=g[i,f];y=a['raw']
            if r['group']=='supply':continue
            for k,v in a.items():
                less=y['status']=='hit'and v['status']!='hit'
                if less or v['flip'] or r['group']=='anchor':
                    small.append(dict(row=i,group=r['group'],name=r['name'],prompt=y['prompt'],arm=k,
                        natural=y['answer'],changed=v['answer'],before=y['status'],after=v['status'],low=y['low'],
                        t1=y['top'],t2=y['rival'],margin=y['rawMargin'],newMargin=v['pairedMargin'],winner=v['top']))
            if r['group']=='poly':
                ex=dict(row=i,form=f,ref=r['value'],counter=r['counter'],qualifiedBoth=(min(i,r['flip']) in pair),prompt=y['prompt'])
                for k,v in a.items():
                    for col in ('answer','status','pairedMargin','top','changed','flip'):
                        ex[k+'_'+col]=v[col]
                out.append(ex)
        for kind,ii in [('fresh',ids),('fresh_all',range(224)),('poly',[j for j,r in enumerate(rows)if r['group']=='poly']),
                         ('poly_strict',[j for i in pair for j in [i,rows[i]['flip']]])]:
            score={}
            for k in arms[1:]:
                entries=[g[i,f][k]for i in ii if k in g[i,f]]
                if not entries:continue
                score[k]=dict(n=len(entries),flip=sum(x['flip'] for x in entries),
                              low=sum(x['low']for x in entries),lowFlip=sum(x['low']and x['flip']for x in entries),
                              outcomes=counts(x['status']for x in entries),pairedLoss=counts(x['status']for x in entries if g[x['row'],f]['raw']['status']=='hit'and x['status']!='hit'),
                              textChanged=sum(x['changed'] for x in entries))
            limits[f'{kind}_{f}']=score
    save(atlas/f'{tag}_poly.csv',out);save(atlas/f'{tag}_contrast.csv',small)
    write(p/'coverage.json',limits)
    print(tag,'fresh unconditional',[(k,v['n'],v['low'],v['flip'],v['lowFlip'])for k,v in limits['fresh_all_0'].items()])
    print(tag,'poly unconditional',[(k,v['n'],v['low'],v['flip'],v['lowFlip'])for k,v in limits['poly_0'].items()])
    print('matched control counts',sum(y['same']is not None for y in stats['matches']),sum(y['diff']is not None for y in stats['matches']))
    lines=['# '+tag+' · 同一名称的两种语境','','逐词并列两种问法下的自然续写。显示至本次实际停点。达到长度上限或无法判定的保留原文。每行最后一格仅标记首词元受到影响的条件，不评判正误。','','|行|名称|语境|type 后续写|kind 后续写|改变首词元的条件|','|---|---|---|---|---|---|']
    for i,r in enumerate(rows):
        if r['group']!='poly':continue
        def clean(y):return y['answer'].strip().replace('\n',' ').replace('|','/')+'〔'+y['status']+'〕'
        change=[f"{f} {k}"for f in (0,1)for k,y in g[i,f].items()if y['flip']]
        lines.append('|'+str(i)+'|'+r['name']+'|'+r['cue']+'|'+clean(g[i,0]['raw'])+'|'+clean(g[i,1]['raw'])+'|'+', '.join(change)+'|')
    (p/'poly.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:details(tag)
