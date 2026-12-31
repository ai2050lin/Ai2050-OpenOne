"""Exploratory counterbalanced repeated colors. No additional model executions."""
from p4803_stats import *
def main():
    d=read(R/'test.json');b=data('base')
    ix=collections.defaultdict(dict)
    for i in d['eligible']:
        x=b[i]
        if x['kind']=='color':ix[x['name']][x['form']]=i
    pairs=[];seen=set()
    for p,q in itertools.combinations(ix,2):
        for j,k in itertools.combinations(sorted(set(ix[p])&set(ix[q])),2):
            if j>=4:continue
            i,h,s,t=ix[p][j],ix[q][j],ix[p][k],ix[q][k]
            if b[i]['label']!=b[h]['label']or any(b[u]['tokens'][0]!=b[v]['tokens'][0]or len(d['seq'][u])!=len(d['seq'][v])for u,v in [(i,h),(s,t)]):continue
            lang='en-zh'if k>=4 else 'en-en'
            if (p,q,lang)in seen:continue
            seen.add((p,q,lang))
            pairs.append(dict(a=p,b=q,lang=lang,cat=int(b[i]['cat']==b[h]['cat']),label=b[i]['label'],i=i,h=h,s=s,t=t))
    i,h,s,t=[np.array([r[k]for r in pairs])for k in 'ihst']
    def add(tag,x):
        v,w=x[i]-x[h],x[s]-x[t]
        c=(v*w).sum(1);scale=np.linalg.norm(v,axis=1)*np.linalg.norm(w,axis=1)
        for r,num,den in zip(pairs,c,scale):
            r[tag]=float(num/den)if den else None
    f=np.load(R/'base/trace.npz')
    for k in f.files:
        if re.fullmatch(r'h[0-9]+',k):add(k,f[k][1].astype(float))
    ids=d['units']+d['controls']
    z=np.load(R/'base/native.npz')['z'][:,ids].astype(float)/np.load(prev82/'base/native.npz')['z'][d['discovery']][:,ids].astype(float).std(0)
    for n,k in enumerate('V I F ctrlV ctrlI ctrlF'.split()):add(k,z[:,32*n:32*n+32])
    save(atlas/'crossed.csv',pairs)
    for lang in ('en-en','en-zh'):
        rows=[r for r in pairs if r['lang']==lang and r['cat']]
        print(lang,len(rows),len({r[k]for r in rows for k in 'ab'}))
        for k in 'h8 h14 h20 h26 h30 h36 V I F ctrlV ctrlI ctrlF'.split():
            vals=[r[k]for r in rows if r[k]is not None];print(k,sum(v>0 for v in vals),round(np.mean(vals),3))
    v=data('trial');cases=collections.defaultdict(dict)
    for x in v:cases[x['case']][x['arm']]=x
    rows=[]
    for c,arms in cases.items():
        x=b[arms['natural']['seq']]
        if x['kind']!='color':continue
        for k,y in arms.items():
            if held(y,x):continue
            hues=set(re.findall('[a-z]+',y['text'].lower()))&set(colors)
            status='limit'if y['stop']=='limit'else 'none'if not hues else 'alternative'if x['label']not in hues else 'mixed'if len(hues)>1 else 'retains'
            rows.append(dict(case=c,arm=k,name=x['name'],label=x['label'],text=y['text'],status=status))
    save(atlas/'errors.csv',rows)
    print(collections.Counter((r['arm'],r['status'])for r in rows if r['arm']in ['core','both','rescueZ','all','template','within','ctrlCore']))
if __name__=='__main__':main()
