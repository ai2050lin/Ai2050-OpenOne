from p4642_score import *
def masks(o,tag):
    h=o[tag];n=h['end']-h['start'];k=h['k'];g=n-k-1
    x=np.arange(n);r=np.isin(x,h['random']);end=x==n-1;word=x>g
    clean=o['two'] and all(not (r==q).all() and not (r!=q).all() for q in (word,end))
    pool={'role':n-1 if o['form']else g,'first':0,'last':n-1,'before':g,'penult':n-2}
    pred={}
    for name,ref in [('end',end),('word',word)]:
        a=r==ref
        pred[name]={key:bool(a[j])for key,j in pool.items()}
        pred[name].update(majority=bool(a.mean()>=.5),positive=True)
    return dict(pred=pred,clean=clean,n=n)
def make():
    check_write(A,1<<24);r=[v for v in read(A/'panel.json')if not v['train']]
    assert not (A/'anchor_lock.json').exists() and not (A/'gmap1/y.npy').exists()
    write(A/'anchor_pred.json',{tag:[masks(v,tag)for v in r]for tag in ['qwen','glm']})
    write(A/'anchor_lock.json',dict(time=time.time(),hash=sha(A/'anchor_pred.json'),code=sha(Path(__file__)),doc=sha(A/'anchor.md')))
def main(tag):
    check_write(A,1<<24);doc=read(A/'anchor_lock.json')
    assert doc['code']==sha(Path(__file__))and doc['hash']==sha(A/'anchor_pred.json')
    pred=read(A/'anchor_pred.json')[tag];p=valid42(tag[0]+'map1')
    if tag=='glm':assert doc['time']<read(p/'opened.json')['time']
    r=[v for v in read(A/'panel.json')if not v['train']];y=np.load(p/'y.npy');d=effects(y)
    f=np.array([v['group']for v in r]);form=np.array([v['form']for v in r]);clean=np.array([h['clean']for h in pred])
    good=y[:,0].argmax(1)==np.array([u['gold']for u in r])
    out={}
    for name,j in [('end',1),('word',3)]:
        sim=cos(d[:,j],d[:,4]);truth=sim>=0
        q={k:np.array([o['pred'][name][k]for o in pred])for k in pred[0]['pred'][name]}
        res={};ok={k:(a==truth).astype(float)for k,a in q.items()}
        for label,m in dict(all=f==f,clean=clean,sci=clean&(form==0),alias=clean&(form==1),correct=clean&good,conflict=clean&(q['before']!=q['last']),length=clean&np.array([v['n']>=5 for v in pred])).items():
            ff=f[m];res[label]=dict(n=int(m.sum()),families=len(set(ff)),weak=int(sum(abs(sim[m])<.1)),correct={k:int(v[m].sum())for k,v in ok.items()},accuracy={k:ci0(ff,a[m])for k,a in ok.items()},gain={k:ci0(ff,(ok['role']-a)[m])for k,a in ok.items()})
        out[name]=res
    write(A/(tag+'_anchor.json'),out);print(tag,res['clean']['n'],res['clean']['correct'])
if __name__=='__main__':make()if sys.argv[1]=='make'else main(sys.argv[1])
