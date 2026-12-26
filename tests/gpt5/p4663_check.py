from p4663_analyze import B,read,write,sha,np,stat,frame,gold,indices,design,check_write
import csv
def review(tag,version):
    check_write(B,1<<26)
    d=B/(tag[0]+'r')
    for k,h in read(d/'done.json').items():assert sha(d/k)==h
    data=np.load(d/'scores.npz')
    wr=np.load(d/'writes.npz')
    other=np.load(B/version/'writes.npz')
    baseline=data['full'].astype(float)
    truth=np.tile(gold,4)
    acc=frame(baseline.argmax(-1)==truth)
    assert abs(wr['natural']-other['natural']).max()<.005
    assert abs(wr['corrupt']-other['B8_other_V']).max()<.005
    assert abs(wr['bothAll']-wr['natural']).max()<.005
    def err(x):
        v=x.astype(float)-baseline
        v=v-v[np.arange(len(truth)),truth,None]
        return frame(np.sqrt(np.sum(v*v,axis=-1)/10))
    error={k:err(data[k]) for k in data.files}
    def layererr(k):
        return frame(np.linalg.norm(wr[k]-wr['natural'],axis=-1))
    report={}
    for j,q in enumerate(['typical','usual']):
        results={}
        init=error['corrupt'][:,j]
        for k,e in error.items():
            left=e[:,j]
            change=init-left
            row=dict(remaining=float(left.mean()),recovery=float(change.mean()/init.mean()),
                     delta=stat(change.mean(0)),on_correct=float(change[acc[:,j]].mean()/init[acc[:,j]].mean()),
                     flip=int((frame(data[k].argmax(-1)!=baseline.argmax(-1))[:,j]).sum()))
            if k in wr:
                row['write_recovery']=float(1-layererr(k)[:,j].mean()/layererr('corrupt')[:,j].mean())
            results[k]=row
        results['against_control']=stat((error['control'][:,j]-error['both'][:,j]).mean(0))
        report[q]=results
    write(B/(tag+'_rescue.json'),report)
    print(tag,'candidate-control',report['usual']['against_control'])
    for k in data.files:
        r=report['usual'][k]
        print(k,np.round([r['remaining'],r['recovery'],r.get('write_recovery',np.nan),r['on_correct']],4),np.round(r['delta'][1:],3))
    metrics=np.load(B/(tag+'_metrics.npz'))
    for k in ['B8_same_V','B8_other_V','B8_same_K','B8_other_K','joint','other','same']:
        raw=np.load(B/version/'scores.npz')[k]
        assert abs(err(raw)-metrics[k+'_margin']).max()<.005
    z=np.load(B/version/'total_center.npy')
    with (B/(tag+'_objects.csv')).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f)
        w.writerow(['id','name','mate','cross','B13_D','B8sameV_RMS','B8otherV_RMS','clampB13_RMS','clampName_RMS','clampQuestion_RMS'])
        for h,i in enumerate(indices):
            names=[design['items'][a]['names'][1]for a in (i,i^1,design['donors'][h])]
            vals=[z[13,1,[2,5],h].mean(),*[metrics[k+'_margin'][:,1,h].mean()for k in ['B8_same_V','B8_other_V']],
                  *[error[k][:,1,h].mean() for k in ['bothAll','name','question']]]
            w.writerow([i,*names,*vals])
            if i in (12,28):print(*names,np.round(vals,3))
if __name__=='__main__':
    for m,v in [('qwen','q1'),('glm','g2')]:review(m,v)
