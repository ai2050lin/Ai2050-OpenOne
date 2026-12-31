from p4801_lock import *
def table(name,x):save(atlas/(name+'.csv'),x)
def sets(d):
    gs={k:[]for k in 'all fruit exact strict new stable family legacy control same inexact low high'.split()}
    seen=set()
    for i,r in enumerate(d['receivers']):
        gs['all'].append(i);gs[r['category']].append(i)
        if r['category']!='fruit':continue
        if r['strict']and r['new']:gs['strict'].append(i)
        if not r['exact']:gs['inexact'].append(i);continue
        gs['exact'].append(i)
        if r['steady']:gs['stable'].append(i)
        if r['new']:gs['new'].append(i)
        if r['family']not in seen:gs['family'].append(i);seen.add(r['family'])
        gs['low'if r['gap']<.4 else'high'].append(i)
    return gs
def avg(x):return float(np.mean(list(x)))
def layers(d,b,gs):
    f=np.load(R/'base/trace.npz');n=d['train']
    target=f['final'].reshape(-1,11,5).max(2).astype(float);target-=target.mean(1,keepdims=True)
    mu=target[:n].mean(0);out=[];pred=[];ids=[r['seq']for r in d['receivers']]
    levels=[0,4,8,14,20,26,30,34,36,38,39]
    # Post hoc selection audit. All non-excluded fruit answers including failures.
    ix0=[i for i,x in enumerate(b)if i>=n and not x['excluded']and x['kind']=='fruit']
    work=np.array([colors.index(b[i]['label'])for i in ix0])
    def audit(pos,L,v):
        a=v[ix0];yy=target[ix0].argmax(1)
        out.append(dict(panel='unfiltered',pos=pos,L=L,n=len(yy),lead=int(sum(a.argmax(1)==yy)),labelHit=int(sum(a.argmax(1)==work)),rmse=float(np.mean((a-target[ix0])**2)**.5)))
    audit('mean',0,np.broadcast_to(mu,target.shape));audit('natural',40,target)
    def row(panel,pos,L,v,ii):
        rows=[d['receivers'][i]for i in ii];y=np.array([r['top']for r in rows]);s=np.array([r['second']for r in rows])
        ix=np.arange(len(ii));a=v[[ids[i]for i in ii]]
        out.append(dict(panel=panel,pos=pos,L=L,n=len(ii),lead=int(sum(a.argmax(1)==y)),gap=avg(a[ix,y]-a[ix,s]),rmse=float(np.mean((a-target[[ids[i]for i in ii]])**2)**.5)))
    for L in levels:
        H=f['h'+str(L)]
        for j,pos in enumerate(['name','last','both']):
            z=H[j]if j<2 else np.concatenate(H,axis=1)
            z=z.astype(float);z-=z[:n].mean(0);z/=np.maximum(1e-9,np.linalg.norm(z,axis=1,keepdims=True))
            pr=mu+(z@z[:n].T)@np.linalg.solve(z[:n]@z[:n].T+np.eye(n)*.1,target[:n]-mu)
            audit('fit_'+pos,L,pr)
            if j<2:
                v=f['lens'+str(L)][j].reshape(-1,11,5).max(2)
                v=v-v.mean(1,keepdims=True)
            for group in ('exact','all','family','new'):
                if not gs[group]:continue
                row(group,'fit_'+pos,L,pr,gs[group])
                if j<2:row(group,pos,L,v,gs[group])
                if not j and not L:
                    row(group,'mean',L,np.broadcast_to(mu,target.shape),gs[group]);row(group,'final',40,target,gs[group])
            if j==2:
                for i,id in enumerate(ids):pred.append(dict(case=i,L=L,**dict(zip(colors,pr[id]))))
    table('formation',out);table('predictions',pred)
    return [r for r in out if r['panel']=='exact']
def run():
    atlas.mkdir(exist_ok=True)
    d=read(R/'test.json');gs=sets(d);b=outputs('base');v=outputs('route')
    t=np.load(R/'route/trace.npz');u=t['unit'];g=collections.defaultdict(dict);rows=[];teams=[];members=[]
    with (R/'case_results.jsonl').open('w',encoding='utf8')as file:
        for x in b:file.write(json.dumps(dict(stage='base',trace=x),ensure_ascii=False)+'\n')
        for i,x in enumerate(v):
            c=x['case'];k=x['arm'];r=d['receivers'][c];a=b[x['seq']]
            z,_,status=parse(x['text'],x['stop']);one=z[0]if status=='single'else None
            score=np.array(x['colors55']).reshape(11,5)
            if k=='natural':
                fixed=score.argmax(1);nat=score.max(1);assert x['tokens']==a['tokens']
                for m,key in enumerate(('P','I','C','ctrlP','ctrlI','ctrlC')):
                    for j,id in enumerate(r['teams'][m]):
                        h=8*m+j
                        members.append(dict(case=c,seq=x['seq'],name=a['name'],part=a['slot'],winner=r['winner'],rival=r['rival'],role=key,unit=id,gate=u[i,0,h],up=u[i,1,h],product=u[i,2,h],panel=c in gs['exact']))
            cur=score[np.arange(11),fixed];delta=cur-nat;y,l=r['top'],r['second'];other=float(np.delete(delta,[y,l]).mean())
            base=g[c].get('natural',{})
            m=dict(idx=i,case=c,arm=k,seq=x['seq'],prompt=a['prompt'],name=a['name'],slot=a['slot'],family=r['family'],exactFruit=c in gs['exact'],winner=r['winner'],second=r['rival'],A=r['ca'],B=r['cb'],answer=x['text'],stop=x['stop'],status=status,one=one,held=one==r['winner'],sameTokens=x['tokens']==a['tokens'],orig2=x['tokens'][0]==r['rivalID'],color2=one==r['rival'],hitA=one==r['ca'],hitB=one==r['cb'],margin=x['margin'],change=x['margin']-base.get('margin',x['margin']),rawY=delta[y],rawK=delta[l],others=other,dY=delta[y]-other,dK=delta[l]-other,dGap=delta[y]-delta[l],gap=cur[y]-cur[l],ab=cur[colors.index(r['ca'])]-cur[colors.index(r['cb'])],z9884=float(u[i,2,16]),post9884=float(u[i,3,16]))
            g[c][k]=m;rows.append(m);file.write(json.dumps(dict(stage='route',trace=x,**m),ensure_ascii=False)+'\n')
    table('answers',rows);table('units',members)
    counts=[];details={};extras=[]
    for group,ii in gs.items():
        if not ii:continue
        for key in g[0]:
            h=[g[i][key]for i in ii]
            counts.append(dict(panel=group,arm=key,n=len(ii),**{k:sum(x[k] for x in h)for k in 'held sameTokens orig2 color2 hitA hitB'.split()},**{k:avg(x[k] for x in h)for k in 'rawY rawK others dY dK dGap change z9884'.split()}))
        for part in ('P','I','C'):
            for w in ['*']+sorted(set(d['receivers'][i]['winner']for i in ii)):
                use=[i for i in ii if w=='*'or d['receivers'][i]['winner']==w]
                vals=np.array([[g[i]['drop'+part][k]-g[i]['ctrl'+part][k] for k in ('dY','dK','dGap')]for i in use])
                a=[g[i]['drop'+part]for i in use]
                teams.append(dict(panel=group,group=part,color=w,n=len(use),lost=sum(not x['held']for x in a),Y=avg(x['dY']for x in a),K=avg(x['dK']for x in a),YvsCtrl=vals[:,0].mean(),KvsCtrl=vals[:,1].mean(),Ylower=int(sum(vals[:,0]<0)),Khigher=int(sum(vals[:,1]>0)),gap=vals[:,2].mean()))
        h=[g[i] for i in ii];both=[(g[i][k+k],d['receivers'][i],k)for i in ii for k in 'AB']
        err=[x for x,r,k in both if not x['held']]
        item=dict(n=len(ii),families=len(set(d['receivers'][i]['family']for i in ii)),failed=len(err),second=sum(x['orig2'] for x in err),secondColor=sum(x['color2'] for x in err),
              hit=sum(x['hit'+k]for x,r,k in both),reverse=sum(x['hit'+('A'if k=='B'else'B')]for x,r,k in both),bidirectional=sum(x['AA']['hitA']and x['BB']['hitB']for x in h),
              forecast=sum(r['forecast'+k]==('donor'if x['hit'+k]else'hold'if x['held']else'second'if x['orig2']else'other')for x,r,k in both))
        for k,tgt in [('off','replay'),('off','offRestore'),('dropAll','replayAll'),('dropAll','restoreP'),('dropAll','restoreI'),('dropAll','restoreC'),('AA','fixA'),('BB','fixB')]:
            item[tgt]=[sum(not x[k]['held']and x[tgt]['held']for x in h),sum(x[k]['held']and not x[tgt]['held']for x in h)]
        for k,j in [('AA','BB'),('ctrlA','ctrlB'),('rawA','rawB'),('h6A','h6B'),('h22A','h22B'),('freeA','freeB'),('fixA','fixB')]:
            delta=[x[k]['ab']-x[j]['ab']for x in h];item[k+'vs'+j]=[int(sum(v>0 for v in delta)),avg(delta)]
        details[group]=item
    table('arms',counts);table('contrast',teams)
    formation=layers(d,b,gs)
    write(R/'stats.json',dict(groups=gs,panels=details,formation=formation))
    print(details['exact'],details['all'])
if __name__=='__main__':run()
