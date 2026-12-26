from p4615_score import *
import csv
def table(name,fields,rows):
    with (T/(name+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f);w.writerow(fields.split());w.writerows(rows)
def atlas():
    check_write(T,1<<24)
    frames=read(E/'test1/rows.json')
    tr=np.load(good(T/'trace1')/'trace.npz')
    gr=read(T/'groups.json')
    dis=read(T/'locked.json')['train']
    held=[i for i,v in enumerate(frames)if v['pair']>=12]
    d=good(T/'causal1')
    arms=read(d/'design.json')['arms']
    y=np.load(d/'scores.npy').astype(float)
    delta=centers(y-y[0])
    s=delta.reshape(len(y),256,11)
    cost=(s**2).mean(-1)
    names=[v['ab']for v in pairs]
    nrows=[];nodes=[];mag=[];layer=[];sr=[];feat={}
    for j in range(8,20):
        g=gr[str(j)]
        x=tr[str(j)].astype(float)
        xabs=x[:,1]/x[:,1].sum(-1,keepdims=True)
        normal=x[:,0]/x[:,1].sum(-1,keepdims=True)
        for key in ['candidate','active','random']:
            ix=g[key]
            strength=xabs[:,ix].sum(1)
            signed=normal[:,ix].sum(1)
            size=np.linalg.norm(x[:,2,ix],axis=1)
            layer.append([j,key,strength[dis].mean(),strength[held].mean(),size[held].mean(),signed[held].mean()])
            for p,a in enumerate(ix):
                nodes.append([j,'MLP' if j<14 else 'head',key,a,xabs[dis,a].mean(),xabs[held,a].mean(),normal[held,a].mean(),x[held,2,a].mean(),g['strength'][p]if key=='candidate'else ''])
            if key=='candidate':feat[j]=normal[:,ix]
            for i,r in enumerate(frames):
                nrows.append([i,r['pair'],r['id'],r['form'],r['q'],j,key,signed[i],strength[i],size[i]])
    table('nodes','block type membership index discovery_share test_share test_signed test_magnitude centrality',nodes)
    table('layers','block membership discovery_share test_share test_magnitude test_signed',layer)
    table('responses','row pair plant form template block membership signed_share absolute_share magnitude',nrows)
    for i,r in enumerate(frames):
        h=r['pair'];item=names[h][int(r['id']==names[h][1]['id'])]
        sr.append([i,h,pairs[h]['family'],r['id'],item['names'][r['form']],r['form'],r['q'],r['start'],r['end'],len(r['ids'])-1,r['text'],int(h>=12),int(y[0].reshape(-1,11)[i].argmax()==pairs[h]['gold']),*cost[:,i]])
    table('plants','row pair family id name form question start end_exclusive readout prompt held eligible '+' '.join(arms),sr)
    cos={}
    for kind,jj in [('M',range(8,14)),('H',range(14,20))]:
        val=np.concatenate([feat[j]for j in jj],1).reshape(2,32,4,-1)[:,12:]
        c,h=pair(val)
        def by(a):
            return dict(form=ci(cs(a[0],a[1]).mean(1)),alias=ci(cs(a[0],a[1,:,::-1]).mean(1)),gap=ci((cs(a[0],a[1])-cs(a[0],a[1,:,::-1])).mean(1)))
        cos[kind]={'common':by(c),'difference':by(h)}
    write(T/'profiles.json',cos)
    print(cos)
if __name__=='__main__':atlas()
