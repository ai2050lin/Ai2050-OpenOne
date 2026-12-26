"""Exploratory decomposition of paired cross-sample gradient inner products by token location."""
from p4651_transfer import *
def sources(tag):
    p=L/tag
    doc=read(L/('qwen.json' if tag[0]=='q'else 'glm.json'))[:64]
    d=np.load(p/'plantgrad.npz');w=np.load(p/'plantsteps.npz');audit=np.load(L/(tag+'_transfer.npz'))
    ids=d['ids'];idx=np.arange(64);other=idx^1
    u=w['uj'];dy=w['dj'];m=u.shape[1]//2
    u=u[:,:m].astype(float);dy=dy[:,:m].astype(float)
    scale=np.sqrt(d['wgram'][:,0,0].astype('d'))/w['norms'][2,:,1]
    tok=Tokenizer.from_file(str((Q if tag[0]=='q' else G)/'tokenizer.json'))
    b=np.zeros((64,4,m));prefix=np.zeros(ids.shape,bool)
    for i,o in enumerate(doc):
        a=o['rows'][0]
        name=tok.decode(a['ids'][a['start']:a['end']])
        genus=name.split()[0]
        sg=tok.encode(genus,add_special_tokens=False).ids
        l=a['start'];r=l+len(sg);h=a['end']
        assert a['ids'][l:r]==sg and r<h
        prefix[i]=np.isin(ids[i],sg)
        b[i,0,:l]=1;b[i,1,l:r]=1;b[i,2,r:h]=1;b[i,3,h:len(a['ids'])]=1
    Egram=(w['e1']@d['z'][other,0].sum(1).transpose(0,2,1))*(ids[:,:,None]==ids[other,None,:])
    pe=(Egram*prefix[:,:,None]).sum((1,2))
    qkv=np.split(dy,[u.shape[-1],(dy.shape[-1]+u.shape[-1])//2],2)
    prod=(u@u[other].transpose(0,2,1))*scale[other,None,None]
    grid=np.stack([b@(prod*(v@v[other].transpose(0,2,1)))@b[other].transpose(0,2,1) for v in qkv],1)
    err=float(abs(grid.sum((2,3))-audit['w']).max())
    assert err<1e-4 and abs(Egram.sum((1,2))-audit['e']).max()<1e-4
    allW=grid.sum(1)
    out=dict(maxError=err,air='source position by recipient position. prefix, genus, epithet, question',
             table=allW.mean(0).tolist(),byChannel=grid.mean(0).tolist(),Egenus=ci(pe),Eother=ci(audit['e']-pe),
             Wgenus=ci(allW[:,1,1]),Wother=ci(allW.sum((1,2))-allW[:,1,1]),teacher=[ci(v)for v in allW.sum(2).T],
             Wname=ci(allW[:,1:3,1:3].sum((1,2))),WnameBothExcluded=ci(allW[:,[0,3]][:,:,[0,3]].sum((1,2))))
    write(L/(tag+'_sources.json'),out)
    np.savez(L/(tag+'_sources.npz'),grid=grid,Egram=Egram,prefix=prefix)
    print(tag,'E genus',out['Egenus'],'others',out['Eother'],'W genus',out['Wgenus'],'others',out['Wother'])
    print(allW.mean(0).round(4))
if __name__=='__main__':sources(sys.argv[1])
