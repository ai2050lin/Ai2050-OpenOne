"""Pointwise estimates and final viewer combining cross and post hoc query arms."""
from p4570_analyze import *
from p4570_focus import TAGS
def readout(tag):
    check_write(ROOT70,32*2**20)
    root=ROOT70/tag
    d=root/'local'
    ix=jsonread(d/'index.json')
    need(ix['state']=='completed','completed')
    check(root/'offline_plan.json',ix['plan'])
    p=jsonread(root/'offline_plan.json')
    need(p['design']['arms']==TAGS and p['offline'] and not p['receipt'],'offline')
    for f,h in p['code'].items():check(Path(__file__).with_name(f),h)
    for f,h in ix['files'].items():check(d/f,h)
    for f,h in jsonread(R/'index.json')['files'].items():check(R/f,h)
    doc=jsonread(R/'atlas.json')
    z=np.load(d/'field.npz')
    raw=z['score'][:,:,:11].astype(float)
    pred=raw.argmax(2)
    pred[(raw==raw.max(2,keepdims=True)).sum(2)>1]=-1
    hits=pred.reshape(334,4,-1)==gold[:,None,None]
    s=np.load(ROOT70/'cross1/local/field.npz')['score'][:,:,:11].astype(float)
    need(np.array_equal(raw[:,[0,1,2,12]],s[:,[1,20,1,26]]),'replication')
    a1=raw-raw.mean(-1,keepdims=True)
    f=s[:,0]-s[:,0].mean(1,keepdims=True)
    errors=((a1-f[:,None])**2).sum(2).reshape(334,4,-1)
    diff=a1[:,[3,5,14]]-a1[:,[2,4,13]]
    aim=diff[np.arange(len(diff))^1,0]
    dist=((diff-aim[:,None])**2).sum(2).reshape(334,4,3)
    denom=dist[:,:,0]
    rawmove=aim-diff[:,0]
    projected=((diff[:,1]-diff[:,0])*rawmove).sum(-1).reshape(334,4)
    ref=errors[:,:,0]
    amounts=z['norm'].astype(float)
    rel=np.abs(amounts[:,:,0]-amounts[:,:,1])/np.maximum(amounts[:,:,0],1.e-12)
    print('reflected Q realized dose mismatch quantiles',np.quantile(rel,[0,.5,.95,1]))
    rows=[];summary={}
    for group,mask in [('all',np.ones(334,bool)),('strict',strict)]:
        ids=np.flatnonzero(mask)
        wt=np.vstack(weights(tuple(ids)))
        for form,sl in [('both',slice(None)),('taxon',slice(0,2)),('alternate',slice(2,4)),('flower',slice(0,4,2)),('leaf',slice(1,4,2))]:
            cells={}
            def metric(name,arr,base,count=None):
                num=wt@arr[ids,sl].mean(1)
                div=wt@base[ids,sl].mean(1)
                need(div.min()>0,'empty')
                x=num/div
                lo,hi=np.quantile(x[1:],[.025,.975])
                cell=dict(group=group,form=form,n=len(ids),arm=name,value=x[0],lo=lo,hi=hi,correct=count,total=arr[ids,sl].size)
                cells[name]=cell
                rows.append(cell)
            for j,key in enumerate(TAGS):
                metric(key,ref-errors[:,:,j],ref,int(hits[ids,sl,j].sum()))
            metric('switchQ',denom-dist[:,:,1],denom)
            metric('mirrorQ',denom-dist[:,:,2],denom)
            metric('vsMirror',dist[:,:,2]-dist[:,:,1],denom)
            metric('projection',projected,denom)
            if group=='all':summary[form]=cells
            if group=='all' and form=='both':
                for key,r in cells.items():print(key,*(round(float(r[k])*100,3) for k in ['value','lo','hi']),r['correct'])
    dest=ROOT70/'readout'
    dest.mkdir(exist_ok=True)
    with (dest/'query.csv').open('w',newline='',encoding='utf8')as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    for i,row in enumerate(doc['rows']):
        row['localQ']=pred[i,6:13].tolist()
    doc.update(query=summary,querySource=sha(d/'index.json'),schema='cross.v2')
    save(R/'board.json',doc)
    save(dest/'index.json',dict(board=sha(R/'board.json'),script=sha(Path(__file__)),source=sha(d/'index.json'),csv=sha(dest/'query.csv')))
    print('board',sha(R/'board.json'))
if __name__=='__main__':readout(sys.argv[-1])
