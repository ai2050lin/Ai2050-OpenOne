"""Third-name intervention. Reconstruct the donor map from the isolated BF16 states."""
from p4552_base import *
from p4552_bridge import docs52,TAGS
from p4552_measure import readout,harmonize
def strata(items):
    same=np.array([v['gold'][0]==v['gold'][1]for v in items])
    count=np.array([sum(t[0].split()[-1]==t[1].split()[-1]for t in v['names'])for v in items])
    for k,m in dict(all=same|~same,same=same,different=~same,changed=count==0,both=count==2,one=count==1).items():
        x=[items[i]for i in np.flatnonzero(m)]
        yield dict(group=k,**meta49(x)),m,group49(x)
def run(d,store):
    u=D/'bridge/local';z=np.load(u/'field.npz');docs=docs52()
    items=read(D/'three/local/roster.json')['selected']
    sets=list(strata(items));print('sets',[v for v,_,_ in sets])
    h=unpack(z['single']);n=len(items);start=0;bank={}
    for i,v in enumerate(docs['alone']):
        if i&2:continue
        width=v['pos'][6]-v['pos'][4]
        x=h[start:start+width];start+=width
        require(np.array_equal(x[0,0],x[0,1]),'first')
        bank[i]=x[:,0]-x[:,1]
    require(start==len(h),'offset')
    power=np.zeros((8*n,4,2));rows=[];counts=[];cases0=[];changes=[]
    for i,v in enumerate(docs['alone']):
        m=v['pos'][6]-v['pos'][4]
        for j,b in enumerate([4,5,0,1]):
            a=bank[(i^b)&~2]
            xi=(2*np.arange(m)*(len(a)-1)+(m-1))//(2*(m-1))
            power[i,j,0]=np.square(a[xi]).sum()
    power[:,:,1]=np.sqrt(.5*(power[:,:,0]+power[:,[1,0,3,2],0])/power[:,:,0])
    report={}
    for name in docs:
        require(read(u/(name+'.json'))==docs[name],'exact rows')
        sd=z[name+'Dose'];drift=float(np.max(abs(sd[:,:,:2]/power-1)))
        mismatch=float(np.max(abs(sd[:,::2,2]/sd[:,1::2,2]-1)))
        report[name]=dict(source=drift,realized=mismatch)
        require(drift<2.e-6 and mismatch<.025,'energy '+str(report))
        y=z[name+'S']
        if name=='alone':
            independent=y.reshape(n,2,2,2,6,15)
            require(np.array_equal(independent[:,:,0],independent[:,:,1]),'duplicates')
        t,c,e,raw=readout(TAGS,sets,items,y,z[name+'R'],z['qk']if name=='repeat'else None)
        for dest,values in [(rows,t),(counts,c),(cases0,e)]:dest.extend([dict(scene=name,**a)for a in values])
        pack(d,name+'.npz',raw,store)
        if name=='repeat':
            odds=z['qk'][...,0].astype(float).reshape(n,2,2,2,6,2,8).mean(-1)
            slots=score49(odds*np.array([[1,-1],[-1,1]])[None,None,:,:,None,None]).mean((2,3))
            for tag,m,agg in sets:
                for r,j,h0 in np.ndindex(2,2,2):
                    k=2+2*j;D0=raw['D'][m,r,:,h0];rate=slots[m,r,:,h0]
                    changes.append(add(dict(**tag,reg=r,arm=TAGS[k],head=h0),agg,dict(value=D0[:,k]-D0[:,k+1],shift=rate[:,k]-rate[:,k+1],F=rate[:,0],C=rate[:,1],X=rate[:,k],Y=rate[:,k+1]),{}))
    for name,table in [('effect',harmonize(rows)),('counts',counts),('pairs',cases0),('select',changes)]:check41(d,name+'.csv',table,store)
    if store:save(d/'dose.json',report)
    else:require(read(d/'dose.json')==report,'dose')
    print(report)
if __name__=='__main__':
    spec=dict(SPEC,crossover='Third name, equal donor RMS. Report signed D changes, gain, paired gap, slot accuracy, and actual output contrast. Split identical epithet both, one, or neither. No list duplicates not independent. Verify doses by integer reconstruction. Small strata descriptive.')
    calc(protocol('transfer',spec,['native','three','bridge','measure','transfer'],['bridge','three']),run)
