"""One separate frame, no retuning of criteria or heads."""
from p4513_wording import *
from p4513_names import crossed,name_metrics
from p4513_effects import PAIRS13
WR13=BASE13/'test'
def scores3(q,log):
    verify_new(q)
    u=np.load(FD13/'units.npz');rows=[];cases=[];out={};native={};ok=jt.rowsets(q)
    draw=draw12(q)
    for j,(mode,pan) in enumerate(data07(FD13)):
        for space,z in [('ten',pan['ten']),('eleven',pan['eleven']),('trio',u[mode][...,:3].astype(float)),('unit9998',u[mode][...,3:].astype(float))]:
            for p,organ in enumerate(['flower','fruit']):
                for k,direction in enumerate(['first','last']):
                    tag='_'.join([mode,'botany',organ,direction,space]);i=2*(p^k)
                    a=z.reshape(85,2,4,32,4,-1)[:,k]
                    w=(a[:,:,:,i+1]-a[:,:,:,i])*(1-2*k)
                    v=out[tag]={};t=w[:,:,5]-w[:,:,4]
                    def run(key,x,c,good=True):
                        r=trial12(draw,t,x,c,good);v[key]=r
                        rows.append(simple12(tag,2526,key,r))
                    P={h:w[:,:,i]-w[:,:,4] for i,h in enumerate(ARM)}
                    for h in ['1','5']:run('shift'+h,P['K'+h],P['wrong'+h])
                    for h,c in PAIRS13:
                        run(h,P[h],P[c],v['shift'+h[1:]]['passed'] if h in ['K1','K5'] else True)
                        run(c,P[c],P[h])
                    run('held',P['queryHeld'],P['K26']);run('only',P['queryOnly'],P['K26'])
                    run('KwithoutV',P['KwithoutV']-P['E25'],0*t)
                    for name,ids in [('T',(1,3)),('K',(4,5)),('KV',(1,5)),('V',(1,4))]:
                        y=crossed(w,ids)
                        for what,x in [('U',y[:,1]-y[:,0]),('S',y.mean(1))]:
                            r,n,rx,dx=name_metrics(q,x,ok)
                            v[name+what]=r;label=tag+'_'+name+what
                            if j==0:native[label]=x
                            else:r['precision']=concord(q,native[label.replace('tail32','native')],x)
                            if space=='ten' and name=='T':
                                for g in range(85):
                                    cases.append(dict(case=label+'_'+str(g),family=fam(q)[g],den=n[g],receiver=rx[g],donor=dx[g]))
        log(mode,j+1,3)
    raw=np.load(FD13/'scores.npz')
    def best(m):
        y=raw[m][...,:11]
        return np.where((y==y.max(-1,keepdims=True)).sum(-1)==1,y.argmax(-1),-1)
    a=best('native');b0=best('tail32');s=np.where(a==b0,a,-1)
    valid=(s[:,1]>=0)&(s[:,3]>=0)
    ch=valid&(s[:,1]!=s[:,3]);same=valid&~ch
    top={};count=lambda m:m.reshape(85,-1).sum(1)
    hit=lambda i:s[:,i]==s[:,3]
    for i,k in enumerate(ARM[:24]):
        top[k]=dict(changed=int(ch.sum()),same=int(same.sum()),restore=int((ch&hit(i)).sum()),keep=int((same&hit(i)).sum()),
            unclear=int(((s[:,i]<0)&ch).sum()),vsPV=ratio(count(ch&hit(i))-count(ch&hit(4)),count(ch),fam(q)))
    g=(np.arange(COUNT)%8<4)
    labels=grid.b.color(raw['native'][:,0,0],q)
    ref=np.array([v['gold'] for v in testrows(q)[:680] if v['field']=='flower'])
    need(ref.shape==(340,),'flower ref')
    log('top',3,3)
    return dict(panels=out,top=top,gates=[read(FD13/(k+'.json')) for k in ['pilot','new']],
        flowerFullVocab=int((labels[g]==ref).sum()),flowerGroup=int((a[g,0,0]==ref).sum()),
        gained=int((ch&hit(5)&~hit(4)).sum()),lost=int((ch&~hit(5)&hit(4)).sum())),cases,rows
if __name__=='__main__':step13(WR13,scores3,dict(source=file_sha(FD13/'index.json'),rules='As frozen in wording and attention. Natural flower full vocabulary and 11-group reference accuracy descriptive, never score fruit truth.'))
