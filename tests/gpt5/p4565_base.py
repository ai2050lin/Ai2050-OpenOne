"""Offline P4563 reuse atlas. Paired rows are fixed before reading any native activity."""
from __future__ import annotations
from pathlib import Path
import csv, json, hashlib, time, datetime as dt, sys, subprocess, platform
import numpy as np
from deploy.storage_policy import check_write
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'tests/gpt5/result'
OLD=P/'p4563'
D=P/'p4565'
OUT=D/'local'
BASE='df9bd0e5f0929161997220cf304e9ea5a5755665f3d2297e798fd37361c1ab46'
KERNEL='545e82bbcaea6b557ccc3021733540ac0f77164c57a81bb016db326dcaf30ccf'
ROSTER='5fe875ecff1e720893d82da993dbf5ebf457daea77673e14a9220e8c8f6cdb48'
# Per slice C-order float32 [comparison,arm,index], names first then queries.
MODES={'route':40,'value':40,'head':40,'gate':17408,'z':17408,'write':17408,'hs':5120,'mean':5120}
def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def jsonread(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8')
def clock():return dt.datetime.now().astimezone().isoformat(timespec='seconds')
def check(p,h):
    need(sha(p)==h,str(p))
def sources():
    check(OLD/'final.json',BASE)
    check(P/'p4560/kernel/local/field.npz',KERNEL)
    check(P/'p4559/roster/local/bank.json',ROSTER)
    doc=jsonread(OLD/'final.json')
    for tag,h in doc['success'].items():
        d=OLD/tag/'local'
        check(d/'index.json',h);idx=jsonread(d/'index.json')
        check(d.parent/'offline_plan.json',idx['plan'])
        need(idx['state']=='completed','incomplete')
        for name,digest in idx['files'].items():check(d/name,digest)
    return doc
def materials():
    k=np.load(P/'p4560/kernel/local/field.npz')
    cat=jsonread(OLD/'audit/local/atlas.json');r=cat['rows']
    a=[v for v in jsonread(P/'p4559/roster/local/bank.json')['subjects'] if v['source']>=0]
    need(len(a)==334 and len(r)==2648 and len(k['diff'])==4,'coverage')
    for i,x in enumerate(a):
        for t in range(4):
            row=r[i*4+t]
            need((row['obj'],row['gold'],row['family'],row['label'])==(x['code'],x['gold'],x['family'],x['names'][t//2]),'alignment')
    return cat,k,a
def groups(r,k,a):
    tests=[]
    def group(key,title,left,right,quads,desc,cluster='object',ref=None):
        if not quads:return
        need(len(set(r[v[0][0]]['obj']for v in quads))==len(quads),'independent anchors')
        need(all(len(t)==len(quads[0])for t in quads),'replicates')
        tests.append(dict(key=key,title=title,a=left,b=right,cases=quads,desc=desc,cluster=cluster,ref=ref))
    beg=list(range(1336,len(r),8))
    panel=lambda i:r[i]['key'].split('-')[0]+'_'+r[i]['group']
    for key,name,source in [('fruit','水果','P4440_fruit'),('veg','其他果蔬','P4440_food'),('bird','鸟类','P4456_bird'),('ufruit','水果 · 无标签','P4455_fruit'),('ufood','食物 · 无标签','P4455_food')]:
        ix=[i for i in beg if panel(i)==source]
        pairs=[[[j,j+1,j+2,j+3]for j in [i,i+4]]for i in ix]
        for owner in pairs:
            for q in owner:
                u,v,w,x=[r[j]for j in q]
                need(u['part']==w['part']and v['part']==x['part']and u['part']!=v['part']and len(set(r[j]['obj']for j in q))==1,'matched parts')
                need(u['ids'][:u['pos'][5]+1]==v['ids'][:v['pos'][5]+1],'leak')
        group(key,name,'先物名','先部位',pairs,'同一物体比较两个部位。两种问法等权，含原答错误。物名在前时，物名位置看不到部位。',ref=[source,'NPvsPN'])
        if key in ['fruit','bird']:
            equal=[q for q in pairs if all(r[w]['pos'][4]==r[x]['pos'][4]and r[u]['pos'][7]==r[v]['pos'][7]for u,v,w,x in q)]
            group(key+'Eq',name+' · 等长','先物名','先部位',equal,'上述部位对照的子集。两问法都要求两部位对应的物名和提问末位分别等长。')
    w=k['wrong'];g=k['good'];ii=np.flatnonzero(k['ok']&g&g[w])
    need(len(ii)==210,'matches')
    for i in ii:need(a[i]['genus']==a[w[i]]['genus']and a[i]['gold']==a[w[i]]['gold']and w[i]!=i,'wrong species')
    group('focus','植物 · 换焦点','学名','另一名称',[[[i,i+1,i+2,i+3]] for i in range(0,1336,4)],'同一个名称只换前文的花或叶焦点，问题仍问花色。两列对比不同名称的稳定性，含原答错误。','family')
    for key,title,side,ids in [('alias','学名 → 异名',0,ii),('reverse','异名 → 学名',2,ii),('equal','换名 · 等长',0,ii[k['equal'][ii]]),('strict','换名 · 严格',0,ii[k['strict'][ii]])]:
        pairs=[[[4*i+side+t,4*i+2-side+1-t,4*i+side+t,4*w[i]+2-side+1-t]for t in [0,1]] for i in map(int,ids)]
        group(key,title,'同种换名','同属同色错物',np.asarray(pairs).tolist(),'从同一问题出发换名和前文焦点。双方四问全对，错物按 P4560 冻结，同属且同色。'+dict(equal='两种名称词片数分别配平。',strict='沿用 P4560 严格集。').get(key,''),'family',['taxon'if side==0 else'alias','changed']if key in ['alias','reverse']else None)
    group('surface','同种 · 换写法','同名换焦点','换名换焦点',[[[4*i,4*i+1,4*i,4*i+3],[4*i+1,4*i,4*i+1,4*i+2]] for i in map(int,ii)],'同一批可匹配植物，从学名出发。两组均改变前文焦点，第二组同时换名称。','family')
    # Donor-controlled comparisons. No response values or predicted colors used to choose pairs.
    gen=[s['genus'] for s in a]
    def span(j):
        row=r[j];s,e=row['pos'][4:6];return row['ids'][s:e+1]
    def best(candidates,anchor):
        if not candidates:return None
        return min(candidates,key=lambda j:(abs(len(span(anchor))-len(span(j))),j))
    pairs=[]
    for i in map(int,ii):
        z=4*i;v=4*int(w[i])
        c=best([4*j for j in range(334)if gen[j]!=gen[i] and g[j] and a[j]['gold']==a[i]['gold'] and len(span(4*j))==len(span(v))],z)
        if c is not None:pairs.append([[z+t,v+t,z+t,c+t] for t in [0,1]])
    group('genus','同色 · 换属','同属异物','异属异物',pairs,'学名，同花色。两个对照物名称等长，属名词形仍有混杂。可重用对照物，只作描述。','descriptive')
    for key,title in [('fruit','水果 → 花'),('bird','鸟类 → 花')]:
        pairs=[]
        for i in beg:
            if panel(i)!=('P4440_fruit'if key=='fruit'else'P4456_bird'):continue
            # First template, name first, first part. Same second-domain frame/piece count.
            same=best([j for j in range(0,1336,4)if r[j]['gold']==r[i]['gold']],i)
            if same is None:continue
            other=best([j for j in range(0,1336,4)if r[j]['gold']!=r[i]['gold']and len(span(j))==len(span(same))],i)
            if other is not None:pairs.append([[i,same,i,other]])
        group(key+'Hue',title,'跨类同色','跨类异色',pairs,'首问法物名在前的第一部位，固定锚点对比等长的两个植物学名。按登记色配对，含答错题。模板、供体复用和词形混杂，仅作描述。','descriptive')
    need(set(j for group in tests for q in group['cases']for pair in q for j in pair)==set(range(len(r))),'coverage')
    return tests
