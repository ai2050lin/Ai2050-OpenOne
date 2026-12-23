"""Joint error reduction on native scores, hs12 and within-list attention odds."""
from p4552_base import *
from p4552_native import ARMS
CTRL=dict(H='Hctrl',unit='amp',M='wrongM',gate='up',endM='preM',last='inside',V0='K0',X='Y',S='W',Y='X',W='S')
def harmonize(rows):
    keys=dict.fromkeys(k for row in rows for k in row)
    return [{k:row.get(k,'')for k in keys}for row in rows]
def effects(tags,masking,err,cols,name):
    rows=[]
    for tag,mask,agg in masking:
        for r in range(2):
            e=err[mask,r];d=e[:,1]
            for j,k in enumerate(tags):
                i=tags.index(CTRL.get(k,'C'));v=e[:,j]
                vals=dict(error=v,win=score49(d-v),**{q:u[mask,r,j]for q,u in cols.items()})
                rates=dict(G=(d-v,d),gap=(e[:,i]-v,d))
                for a in ['b0','b1','b2','b3','M','gate','up','H','unit','KV0']:
                    if a in tags:rates['vs'+a]=(e[:,tags.index(a)]-v,d)
                rows.append(add(dict(**tag,read=name,reg=r,arm=k,control=tags[i]),agg,vals,rates))
    return rows
def readout(tags,sets,items,s,fp,L):
    n=len(items);a=len(tags)
    g=np.array([v['gold']for v in items])
    rows=[];counts=[];small=[]
    raw=dict(gold=g)
    for key,Y in [('color',s[...,:11]),('fp',fp)]:
        y=Y.astype(float).reshape(n,2,2,2,a,11)
        top=classify(y);ok=top==g[:,None,None,:,None]
        v=deltas(y);err=sq(v-v[:,:,:1]);raw[key]=v;raw[key+'Top']=top
        h=np.arange(n);margin=np.stack([(v[h,r,:,g[:,0]]-v[h,r,:,g[:,1]])/2 for r in range(2)],1)
        rows+=effects(tags,sets,err,dict(rate=ok.mean((2,3)),margin=margin),key)
        for tag,m,_ in sets:
            for r in range(2):
                z=ok[m,r];u=top[m,r];b=z[...,0];c=z[...,1]
                for j,k in enumerate(tags):
                    a0=z[...,j]
                    counts.append(dict(**tag,read=key,reg=r,arm=k,correct=int(a0.sum()),all4=int(a0.all((1,2)).sum()),all8=int(ok[m,:,:,:,j].all((1,2,3)).sum()),
                        lost=int((b&~a0).sum()),restored=int((b&~c&a0).sum()),broken=int((b&c&~a0).sum()),changed=int((u[...,0]!=u[...,j]).sum())))
    if L is not None:
        sel=signed(L.astype(float).reshape(n,2,2,2,a,2,8,2)[...,0].mean(-1));raw['D']=sel
        for i,key in enumerate(['D','ref']):
            w=sel[...,i];rows+=effects(tags,sets,(w-w[:,:,:1])**2,dict(rate=score49(w),value=w),key)
    for i,r,j in np.ndindex(n,2,a):
        t0=raw['colorTop'][i,r,:,:,j]
        small.append(dict(i=i,reg=r,arm=tags[j],top=t0.tolist(),gold=g[i].tolist(),correct=int((t0==g[i]).sum()),
            D=float(raw['D'][i,r,j,0])if L is not None else '',loss=float(sq(raw['color'][i,r,j]-raw['color'][i,r,0]))))
    return rows,counts,small,raw
def run(d,store):
    data=bench();items=data['items'];n=len(items);ix=data['ix']
    sets=list(groups(items));m=sets[1][1];u=D/'native/local'
    z=np.load(u/'field.npz');old=np.load(SRC51/'native/local/field.npz')
    require(read(D/'native/offline_plan.json')['design']['arms']==ARMS and read(SRC51/'native/offline_plan.json')['design']['arms'][:3]==['F','C','early'],'arms')
    s=z['score'];prior=old['score'].reshape(151,8,-1,15)[ix][:,:,[0,2]]
    h12=z['h12'].reshape(n,8,5120)
    replay=dict(score=int(np.count_nonzero(s.reshape(n,8,-1,15)[:,:,:2]!=prior)),terminal=int(np.count_nonzero(h12!=old['terminal'].reshape(151,8,2,5120)[ix,:,0])))
    require(not any(replay.values()),'prior exact '+str(replay))
    rows,counts,small,raw=readout(ARMS,sets,items,s,z['fp'],z['qk'])
    local=z['local'].astype(float).reshape(n,2,2,len(ARMS),4).mean(2)
    rows+=effects(ARMS,sets,local[...,2],dict(energy=local[...,3]),'h12')
    trace=[];control=[];swaps=[]
    for l in range(4):
        rec=read(u/f'B{l}.json')
        H=rec['H'];J=rec['Hctrl']
        for key,col in [('H','impact'),('unit','neurons'),('amp','amplitude')]:
            require(rec[key]==np.argsort(-z[col][l].min(0),kind='stable')[:len(rec[key])].tolist(),'ranking')
        require(not set(H)&set(J)and not set(rec['unit'])&set(rec['amp']),'disjoint')
        for r in range(2):
            w=z['mass'][l,r]
            control.append(dict(block=l,reg=r,H=H,other=J,mass=float(w[H].mean()),control=float(w[J].mean()),mae=float(abs(w[H]-w[J]).mean()),max=float(abs(w[H]-w[J]).max())))
    for l in [0,1,2,3,11]:
        fields=z['B'+str(l)]if l<4 else h12.reshape(n*8,1,5120)
        a=unpack(fields).reshape(n,2,2,2,-1,5120)
        if l<4:require(np.array_equal(a[m,0,:,0,2],a[m,0,:,1,2]),'identical terminals under cut')
        if l==0:
            b=a[m,0];F=b[:,:,:,1];opp=F[:,:,::-1]
            require(np.array_equal(b[:,:,:,5],opp),'KV0 swap')
            d0=sq(F-opp).mean((1,2))
            for j,k in enumerate(['V0','K0','KV0'],3):
                v=sq(b[:,:,:,j]-opp).mean((1,2))
                for tag,mask,agg in sets:
                    if tag['group']in ['assay','core']:continue
                    active=mask[m];u0=v[active];b0=d0[active]
                    swaps.append(add(dict(**tag,arm=k),agg,dict(closer=score49(b0-u0)),dict(G=(b0-u0,b0))))
        for j,key in enumerate(['postAttn','out']if l<4 else ['out']):
            delta=a[:,:,:,0,j]-a[:,:,:,1,j];mean=delta.mean(2)
            cos=(unit(mean[:,0])*unit(mean[:,1])).sum(-1)
            for tag,mask,agg in sets:
                vals=dict(cos=cos[mask],rate=score49(cos[mask]))
                for r in range(2):
                    vals['energy'+str(r)]=sq(delta[mask,r]).mean(1)
                    vals['mirror'+str(r)]=(unit(delta[mask,r,0])*unit(delta[mask,r,1])).sum(-1)
                trace.append(add(dict(**tag,block=l,boundary=key),agg,vals,{}))
    for name,table in [('effect',harmonize(rows)),('counts',counts),('pairs',small),('trace',trace),('control',control),('swaps',swaps)]:
        check41(d,name+'.csv',table,store)
    pack(d,'effects.npz',raw,store)
    if store:save(d/'replay.json',replay)
    else:require(read(d/'replay.json')==replay,'replay')
    print('replay',replay)
if __name__=='__main__':
    calc(protocol('measure',dict(SPEC,analysis='Replay F and early, terminal. Descriptive terminal cosine compares joint switch of list and target names. KV0 must recover opposite in B0 shared-ending group. Compare mean over two orders and both subjects of squared distance to opposite terminal relative to F. Selection D is signed contrast, slot log odds at cue end. All tag effects vs C. H vs Hctrl and unit vs amp. No claim about residual vs MLP necessity.'),['native','measure'],['native']),run)
