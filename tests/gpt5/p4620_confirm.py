from p4620_report import *
def main():
    check_write(B,1<<23)
    for tag in ['capture1','geometry1','edit2','path2','save2','reload1']:
        d=checked(tag);p=read(d/'plan.json')
        assert p['seal']==sha(B/'seal.json')
        for k,h in p['code20'].items():
            if sha(B.parent.parent/k)!=h:assert any(sha(f)==h for f in B.glob('*/*.py')),k
    e=np.load(B/'panel.npz')
    y=winners(e['edited']);n=winners(e['base'])
    x=np.load(B/'path.npz')
    target=new[None,test,None,None]
    hit=(winners(x['panel'])[:,:,:,[0,2]]==target).all(-1)
    solo=int((hit[2]&~hit[:2].any(0)).sum())
    assert np.array_equal((y[1][:,:,[12,14]]==target[0]).all(-1),(y[2][:,:,[12,14]]==target[0]).all(-1))
    order=np.any(y[1][:,:,20:24]!=y[2][:,:,20:24],(1,2))
    fams=np.unique(families[test][order])
    d=checked('reload1');a=np.load(d/'scores.npy')
    rows=read(B/'save2/test.json');labels=read(B/'stress.json')
    out=[]
    for c,lab in enumerate(labels):
        i=lab['pair'];r=c%2
        distractors=0;survey=0;valid=True;wrong=[]
        for j,v in enumerate(rows[:876]):
            def label(z):
                return int(z[:11].argmax())if v['attr']!=2 else 11+int(z[11:].argmax())
            original=label(a[0,j]);changed=label(a[c+1,j])
            if j in range(612,852):survey+=int(original!=changed)
            elif v['pair']!=i:
                if v['q']==8:distractors+=int(original!=changed)
            else:
                if v['attr']==0 and original!=g[i]:valid=False
                expected=new[i]if v['attr']==0 and v['id']==orig['pairs'][i]['ab'][r]['id']else original
                if expected!=changed:wrong.append(j)
        assert lab['spill']==distractors and lab['survey']==survey and lab['local']==(valid and not wrong)
        out.append(wrong)
    write(B/'confirm.json',dict(onlyJoint=solo,changedFamilies=fams.tolist(),stressFailures=out))
    print(solo,len(fams),out)
if __name__=='__main__':main()
