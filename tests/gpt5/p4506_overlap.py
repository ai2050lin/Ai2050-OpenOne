"""Where do K and incoming terminal substitutions matter? No new inference."""
from p4506_base import *
ROOT=BASE/'overlap';D=ROOT/'local';PF=ROOT/'preflight.json'
def prior():prior06()
def design():
    return plan06(__file__,'overlap','原题同属互换后两类分歧和首二差的逐题交叉',
        '若末位残留足以解释后文键缺失的所有错位，则完整前文的首位分歧应嵌套在只补后文 V 的分歧内。若全为近并列，供体首二差大于 0.25 的分歧应为零。',
        '复用原题 plain 数组。按接收题追踪末位与后文 K 的交集和反向新增。按供体分差、接收分差、族、等长、稳定花题、问法和名称分层。天然供体首二差只作解释，非事前预报。',
        'Known data. C subset of NV requires zero C-only cases. Margin-only explanation requires zero donor gaps >0.25 on C or NV conflicts. Native and tail32; require at least one same-case same-direction conflict above threshold in both to call robust exception. No inference retries. CPU900s 72MiB.',
        dict(keys=['N','NV','NK','C'],gap=.25))
def run(q,s):save99(D,q,REF06)
def flags(x):
    y=x['target'].argmax(1);return {k:v.argmax(1)!=y for k,v in x.items()}
def score(q,s,first):
    masks=sub06(q);rows=testrows(q);colors=q['design']['colors'];out=[];rep={};r0={}
    tab=[dict(case=r['case_id'],name=r['noun'],peer=rows[i^2]['noun'],family=r['family'],equal=bool(masks['equal'][i]),
         stable=bool(masks['stable'][i])) for i,r in enumerate(rows)]
    for mode in ['native','tail32']:
        x=old06(mode);b=flags(x);c=b['C'];v=b['NV'];n=b['N'];g=margin(x['target']);h=margin(x['origin'])
        if mode=='native':need([int(z.sum()) for z in [n,v,c,b['origin']]]==[123,62,42,370],'old counts')
        tables=rep[mode]={}
        for i,t in enumerate(tab):
            t.update({mode+'_'+k:colors[int(a[i].argmax())] for k,a in x.items()})
            t[mode+'_gap']=float(g[i]);t[mode+'_initial']=float(h[i])
        for k,m in dict(**masks,small=g<=.25,large=g>.25,over1=g>1,origSmall=h<=.25,origLarge=h>.25,changed=b['origin']).items():
            z=dict(total=int(m.sum()),N=int((n&m).sum()),NV=int((v&m).sum()),C=int((c&m).sum()),both=int((c&v&m).sum()),
                   onlyNV=int((v&~c&m).sum()),onlyC=int((c&~v&m).sum()),newV=int((~n&v&m).sum()),newC=int((~n&c&m).sum()))
            tables[k]=z;out.append(dict(target=mode,arm=k,**z))
        r0[mode]=x
        for k in ['N','NV','C']:
            sel=b[k];masks0=sel&(g>.25)
            tables['err'+k]=dict(median=float(np.median(g[sel])),maxgap=float(g[sel].max()),
                   gen=int(len(set(np.where(sel)[0]%680//8))),families=int(len(set(r['family'] for r,f in zip(rows,sel) if f))),
                   donorTies=int(((g==0)&sel).sum()),armTies=int(((margin(x[k])==0)&sel).sum()))
    rep['robust']={}
    a,d=r0.values()
    for k in ['N','NV','C']:
        m=flags(a)[k]&flags(d)[k]&(a[k].argmax(1)==d[k].argmax(1))&(a['target'].argmax(1)==d['target'].argmax(1))
        rep['robust'][k]=dict(same=int(m.sum()),large=int((m&(margin(a['target'])>.25)&(margin(d['target'])>.25)).sum()))
    if first:cpu_log(D)('complete',1,1)
    return rep,tab,out
if __name__=='__main__':launch06(ROOT,design,run,score,prior,False)
