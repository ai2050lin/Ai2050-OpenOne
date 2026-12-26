"""Consistency checks and local, conditional transfer control. No kernel fitted here."""
from p4665_eval import *
def audit(tag):
    doc,d=get(tag)
    rows=doc['rows']
    far=[a for a in doc['arms']if a['mode']=='far']
    for a in doc['arms']:
        r,h=[rows[a[k]]for k in ['rec','donor']]
        assert r['pos']==h['pos'] and r['start']==h['start'] and r['end']==h['end']
        if a['mode']!='self':assert not set(r['ids'][r['start']:r['end']])&set(h['ids'][h['start']:h['end']])
    q=read(B/(tag+'_report.json'))
    p=np.load(B/(tag+'_pred.npz'))
    ij=p['idx']
    ids=np.array([r['obj']for r in rows])
    for f in read(B/(tag+'_folds.json')):
        train=np.array(f['train'])
        test=np.array(f['test'])
        assert not (p['frames'][train]==8).any() and not set(p['fam'][test])&set(p['fam'][train])
        assert not set(ids[ij[test] if f['strict']else ij[test,0]].flatten())&set(ids[ij[train]].flatten())
    result={}
    for k in [0,4,8]:
        x=np.load(d/f'early{k}.npy')[ij[:,0]].reshape(N,2,9,4,-1)
        delta=float(abs(x[:,:,0:1,:2]-x[:,:,:,:2]).max())
        diff=float(abs(x[:,:,1,2]-x[:,:,2,2]).max())
        other=float(abs(x[:,:,4,2]-x[:,:,2,2]).max())
        assert max(delta,diff,other)<.005
        result[str(k)]=[delta,diff,other]
    z=np.load(d/'scores.npz')
    y=z['y'].astype(float)[:,[j for j,r in enumerate(doc['arms'])if r['mode']=='far']]
    t=terms(y).reshape(N,2,9,3,11)
    result['pre_measured_transfer']={}
    for key,other in [('target',t[:,:,8]),('pre',t[:,:,3]),('here',t[:,:,1]),('hue',t[:,:,5])]:
        result['pre_measured_transfer'][key]=float(1-((other-t[:,:,0])**2).sum()/(other**2).sum())
    result['pair_energy_fraction']=(np.sum(t[:,:,0]**2,axis=(0,1,3))/np.sum(t[:,:,0]**2)).tolist()
    for k in [0,8]:
        pred=p['pred'][1,-1,p['frames']==k].reshape(N,2,3,11)
        real=t[:,:,k]
        R=1-np.linalg.norm(pred-real)**2/np.linalg.norm(real)**2
        assert abs(R-q['forecast']['1'][str(k)]['joint']['R'][0])<1e-9
    # Cross-validate the anchor RMS with explicit target-competitor indexing.
    for j,mode in enumerate(['alias','peerX','farX','peer','far']):
        values=[]
        for h,a in enumerate(doc['arms']):
            r=rows[a['rec']]
            if a['mode']!=mode or r['frame']!=0:continue
            c=words[r['obj']]['gold']
            dlt=z['y'][0,h].astype(float)-z['clean'][a['rec']]
            values.append(np.sqrt(np.mean([(x-dlt[c])**2 for l,x in enumerate(dlt)if l!=c])))
        assert abs(np.mean(values)-q['error'][mode][0])<1e-8
    print(tag,result)
    write(B/(tag+'_checks.json'),result)
if __name__=='__main__':audit(sys.argv[1])
