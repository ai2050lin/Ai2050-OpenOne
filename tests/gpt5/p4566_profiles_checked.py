"""Displayed exact native identifiers for visible cases and a balanced per-object reuse profile."""
from p4566_material import *
def main():
    out=DIR/'profiles_checked'
    check_write(DIR,16*2**20);out.mkdir()
    save(out/'design.json',dict(start=clock(),script=sha(Path(__file__)),mode='Exploratory chart audit. Same historical object in other form vs another labeled object. No identity claims. First prompt and all 16 matched variants separately.',
        comparison='For each of 60 anchors use donor with different object ID from same panel, group, part index, order, distance in the other form, nearest length as fixed by material.json. Does not match answer. All 16 templates averaged within anchor. Report mean overlap across subjects. Watermelon mixed preview on fixed first case. No inference or selection on outcome.'))
    mat=jsonread(DIR/'material.json');src=DIR/'cuda1/local';data=np.load(src/'field.npz')
    direct=[0,16,128,256,320,32,368,1984,2000,2016,2628,2632]
    mm=data['route']
    test=np.r_[0:320,1984:2624]
    opp=np.asarray(mat['donors'])[test,:2]
    need(np.array_equal(opp[:,0],test^8),'donors')
    obs=[];preview=[]
    for name in ['route','value','head','hs','gate','z']:
        for l in [0,7,12,19]:
            for pos in [0,1]:
                if name in ['hs','gate','z']:
                    at=np.load(src/(name+str(l)+'.npy'),mmap_mode='r')
                    pt=np.load(OLD/'capture/local'/(name+str(l)+'.npy'),mmap_mode='r')
                    def raw(x):return (x.view('<u2').astype('<u4')<<16).view('<f4')
                    x=raw(at[:,pos]);extra=raw(pt[[i-2624 for i in direct[-2:]],pos])
                    x=np.concatenate([x,extra])
                else:
                    x=mm[np.r_[0:2624,2628,2632],l,pos,:,['route','value','head'].index(name)]
                if name in ['route','head','value']:
                    need(x.shape==(2626,40),'head axis')
                    need(np.array_equal(x[:2624],np.take(mm[:2624,l,pos],{'route':0,'value':1,'head':2}[name],axis=-1)),'metric')
                    if name=='route'and pos==1 and l==12:
                        need(abs(x[:320:16,3].mean()-np.mean(mm[:320:16,12,1,3,0]))<1.e-8,'fixed H3')
                sq=x.astype(float)**2
                norm=sq.sum(1);ok=norm>0
                p=sq/np.where(ok,norm,1)[:,None]
                for j,i in enumerate(direct):
                    k=i if i<2624 else 2624+j-10
                    if not ok[0]or not ok[k]:continue
                    a=p[0];b=p[k]
                    common=np.minimum(a,b)
                    row=dict(id=i,label=mat['rows'][i]['label'],position=pos,layer=l,metric=name,overlap=common.sum())
                    for col,y in [('shared',common),('other',b-common),('ref',a-common)]:
                        row[col]=int(y.argmax())if y.max()>0 else ''
                        row[col+'Value']=y.max()
                    preview.append(row)
                take=ok[test]&ok[opp].all(1)
                scores=[]
                for donors in opp.T:
                    delta=np.abs(p[test]-p[donors]).sum(-1)
                    scores.append((1-.5*delta).reshape(-1,16).mean(1))
                mask=take.reshape(-1,16).all(1)
                for group in ['fruit','food','bird']:
                    valid=mask & np.array([mat['rows'][i]['group']==group for i in test[::16]])
                    if not valid.any():continue
                    a,b=[v[valid] for v in scores]
                    obs.append(dict(group=group,position=pos,layer=l,metric=name,n=len(a),same=a.mean(),wrong=b.mean(),gap=(a-b).mean(),positive=int((a>b).sum())))
        print(name,clock(),flush=True)
    sample=next(x for x in preview if x['id']==16 and x['position']==1 and x['layer']==12 and x['metric']=='route')
    need(abs(sample['overlap']-.5832)<.000051,'chart preview')
    for name,table in [('watermelon',preview),('owners',obs)]:
        with (out/(name+'.csv')).open('x',encoding='utf8',newline='')as fp:
            w=csv.DictWriter(fp,fieldnames=table[0].keys());w.writeheader();w.writerows(table)
    save(out/'index.json',dict(end=clock(),files={p.name:sha(p)for p in out.iterdir()}))
if __name__=='__main__':main()
