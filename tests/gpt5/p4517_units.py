"""Single column and single head contribution vs cross-layout predictions on unchanged model."""
from p4517_account import *
from p4517_scores import bygen17,predict17,ci17
def units17(q,log):
    need(book(L17)['ok'],'precision gate')
    m,z,full,base,alt,_=layout17()
    p,ids,old,new,W,scale,lg,diff,coeff,beg,avg,raw=data17(q,m,z,full,base,alt)
    need(digest(p)==book(L17)['order'],'grid')
    with np.load(L17/'local'/'components.npz')as f:
        net=f['directMLP'][34];att=f['att'].sum(0)-f['headError'].sum(0);mlp=f['directMLP'].sum(0)
    heads=np.load(L17/'local'/'heads.npy',mmap_mode='r')
    with np.load(D17/'b34.npz')as f:
        Z=B17(f['z']);G=B17(f['gate'][:,9998]).astype(float);U=B17(f['up'][:,9998]).astype(float)
        down=f['down'];norm=f['norm']
    n=len(m['a']);N=2*n;nc=Z.shape[1];k=np.arange(nc)
    s=np.array([v['group'] for v in p]);positive=np.where(np.isin(s[:N],['rescue','reverse']))[0]
    # Control columns based on weights only, excluding 9998.
    avgRow=np.add.reduceat(down.astype(float),beg,axis=0)/np.array(list(map(len,q['design']['choices'])))[:,None]
    strength=np.linalg.norm(avgRow-avgRow.mean(0),axis=0)/norm
    def other(x):return int(np.argmax(np.where(k==9998,-1,x)))
    al=other(strength);large=other(norm)
    rand=int(np.random.default_rng(4517).choice(k[k!=9998]))
    prior=dict(u9998=9998,u1703=1703,align=al,large=large,random=rand)
    target=zero16(diff[:N]);shuffle=np.arange(N)^1
    by=bygen17(m);fams=sorted({g[0] for g,i in by});cnt=len(fams)
    weight=np.zeros((cnt,N),dtype='f')
    for (family,g),ix in by:
        loc=fams.index(family)
        for d in [0,1]:weight[loc,ix*2+d]=1/(len(ix)*2)
    def unit(j):
        return np.add.reduceat(coeff*down[:,j],beg,axis=1)*((Z[new,j]-Z[old,j]).astype(float)*avg)[:,None]
    def loss17(u,tt):return 2*(u*tt).sum(-1)-(u*u).sum(-1)
    # All candidates compete on other families only, unit coefficient. No fitting to the two example sets.
    y=m['y'];cidx=np.array([y[r['j']]for r in p])
    competitors=np.argmax(np.where(np.arange(11)==cidx[:,None],-np.inf,z[ids[old],:11]),1)
    candidate=np.empty((len(positive),nc),float)
    headGain=np.empty((cnt,40*40),float)
    diag=np.empty_like(diff[:N]);rawRank=np.empty((cnt,nc),float)
    check=np.zeros((N,11),float)
    for h in range(0,nc,768):
        stop=min(nc,h+768)
        dz=(Z[new[:N],h:stop]-Z[old[:N],h:stop])*avg[:N,None].astype('f')
        block=np.empty((N,stop-h,11),'f')
        for c0,(lo,hi) in enumerate(zip(beg,[*beg[1:],48])):
            block[:,:,c0]=(coeff[:N,lo:hi].astype('f')@down[lo:hi,h:stop])*dz
        check+=block.sum(1,dtype=float)
        candidate[:,h:stop]=block[positive,:,cidx[positive]]-block[positive,:,competitors[positive]]
        u=zero16(block)
        rawRank[:,h:stop]=weight@loss17(u,target[shuffle,None,:].astype('f'))
        if h%3072==0:log('units',h+1,nc+1000)
    sumGap=float(np.max(abs(check-net[:N])));need(sumGap<1.e-4,'sum '+str(sumGap))
    for i in range(40):
        hv=zero16(heads[i,:N].astype(float))
        headGain[:,i*40:i*40+40]=weight@loss17(hv,target[shuffle,None,:])
    hs0=np.argmax(headGain.sum(0)-headGain,1);us0=np.argmax(rawRank.sum(0)-rawRank,1)
    hs=np.empty((N,11),float);us=np.empty_like(hs)
    for i,(f,h,j)in enumerate(zip(fams,hs0,us0)):
        sel=weight[i]>0;hs[sel]=heads[h//40,:N,h%40][sel];us[sel]=unit(j)[:N][sel]
    gairs={n0:unit(j) for n0,j in prior.items()};a9998=gairs['u9998']
    rawControls={**gairs,'all34':net,'other34':net-a9998,'allMLP':mlp,'allHeads':att,
        'h28_6':heads[28,:,6],'h30_5':heads[30,:,5],'twoHeads':heads[28,:,6]+heads[30,:,5],
        'selectedHead':hs,'selectedUnit':us}
    log('predict',nc,nc+1000)
    results=[];groups={}
    for direction,i in [('NP_PN',0),('PN_NP',1)]:
        t=target[1-i::2];data={}
        for key,val in rawControls.items():
            x=zero16(val[:N][i::2].astype(float))
            R,beta,M=predict17(x,t,by)
            w=draw14([g[0]for g,idx in by]);frozen=(w@(2*M[:,1]-M[:,0]))/(w@M[:,2])
            data[key]=(R,frozen,beta)
        needed=['u1703','align','large','random','selectedUnit']
        for key,(r,s0,beta)in data.items():
            record=dict(direction=direction,method=key,gain=float(beta.mean()))
            for tag,a0 in [('fixed',s0),('cal',r),('vs9998',r-data['u9998'][0])]:
                record[tag],record[tag+'Lo'],record[tag+'Hi']=ci17(a0)
            results.append(record)
        R=data['u9998'][0]
        groups[direction]=bool(R[0]>.10 and ci17(R)[1]>0 and all((R-data[k0][0])[0]>.05 and ci17(R-data[k0][0])[1]>0 for k0 in needed))
    # Decompose observed SwiGLU product difference, preserve actual BF16 rounding as a third term.
    from scipy.special import expit
    A=G*expit(G);dg=(A[new]-A[old])*(U[new]+U[old])/2
    du=(U[new]-U[old])*(A[new]+A[old])/2
    actual=Z[new,9998].astype(float)-Z[old,9998].astype(float)
    role=dg+du
    need(abs(role-(A[new]*U[new]-A[old]*U[old])).max()<1e-10,'symmetric split')
    pp={v:i for i,v in enumerate(positive)};rows=[]
    for i,r in enumerate(p):
        j=cidx[i];k0=competitors[i];t0=lambda x:float(x[i,j]-x[i,k0]);h=heads[:,i,:,j]-heads[:,i,:,k0]
        headId=int(np.argmax(abs(h)))
        unitId='';strongest='';rank='';total=''
        if i in pp:
            imp=candidate[pp[i]];unitId=int(abs(imp).argmax());strongest=float(imp[unitId]);rank=int((abs(imp)>abs(imp[9998])).sum()+1);total=float(np.abs(imp).sum())
        coef=np.add.reduceat(coeff[i]*down[:,9998],beg);mul=(coef[j]-coef[k0])*avg[i]
        rows.append(dict(**r,alternative=inv.HUES[k0],score=t0(diff),all34=t0(net),allMLP=t0(mlp),u9998=t0(a9998),without9998=t0(net-a9998),
          gate=float(mul*dg[i]),up=float(mul*du[i]),productError=float(mul*(actual[i]-role[i])),
          gateBase=float(G[old[i]]),gateFull=float(G[new[i]]),upBase=float(U[old[i]]),upFull=float(U[new[i]]),
          zBase=float(Z[old[i],9998]),zFull=float(Z[new[i],9998]),rank9998=rank,largestUnit=unitId,largestTerm=strongest,mass=total,
          strongestHead='B%d/H%d'%divmod(headId,40),headTerm=float(h.flat[headId]),h28_6=float(h[28,6]),h30_5=float(h[30,5])))
    summary={}
    for name in ['rescue','reverse','fail','retain','all']:
        v=[r for r in rows[:N]if name=='all' or r['group']==name]
        summary[name]={k:float(np.mean([abs(r[k]) for r in v]))for k in ['score','all34','u9998','without9998','gate','up','productError']}
        summary[name].update(n=len(v),sameDirection=sum(float(r['score'])*r['u9998']>0 for r in v))
    return dict(heldFamily={f:[int(uu),int(hh//40),int(hh%40)] for f,uu,hh in zip(fams,us0,hs0)},passed=groups,
        units=prior,errors=sumGap,observed=summary),rows,results
if __name__=='__main__':stage17(U17,units17,dict(question='B34 unit 9998 compared with 1703, static projection norm over down norm across 11, largest down norm, seeded random, and single unit or head maximizing fixed coefficient gain on other families (scientific NP and PN jointly). Controls exclude 9998 except data-driven selector. Include frozen B28/H6 and B30/H5 and both. Evaluate on 616 with opposite layout target full minus genus centered 11-vector. Source is fully observed including source logits in secant. No target logits used at prediction time. Descriptive transfer, not autonomous early prediction. No causal claims.',
  estimates='Fixed unit coefficient and nonnegative single gain calibrated on other families. 4000 family bootstrap with refitted gain conditional on fixed candidate per fold. Post hoc selected rank and margin not evidence. Sum over 17408 direct B34 terms must reproduce B34 projected term to 1e-4. Split SiLU(g)*up symmetrically using unrounded real function plus BF16 product residual. Report same direction against native change and absolute magnitudes, no fractions of storage. Pass primary per G17 spec for calibrated R both directions. CPU 900s 500MiB.'),[G17,L17,X17],['p4517_native.py','p4517_account.py','p4517_scores.py','p4516_transfer.py'])
