from p4619_solve import *
import csv
def main():
    check_write(N,1<<23)
    for k,h in {**read(N/'lock.json'),**read(N/'solver.json')['files']}.items():assert sha(ROOT/k)==h,k
    for tag in ['probe1','capture1','repair1','ablate1']:
        d=verified19(tag)
        plan=read(d/'plan.json')
        for k,h in plan['code19'].items():
            path=N.parent.parent/k
            if sha(path)!=h:path=next(u for u in N.glob('*/code/'+k)if sha(u)==h)
            assert sha(path)==h
    p=read(N/'protection.json');d=verified19('repair1')
    y=np.load(d/'scores.npy').astype(float)
    words=[a[0].strip().lower()for a in read(R/'qwen.json')['names']]
    v=np.load(N/'panel.npz')
    total=0
    with (N/'direction.csv').open('w',encoding='utf-8-sig',newline='')as h:
        w=csv.writer(h);w.writerow(['pair','method','direction','plant','original','target','teach','newPrompt','harmSource','harmNew','pass','rivalLatin','rivalCommon','forecastLatin','forecastCommon','wins_16_original_order'])
        for j,method in enumerate(['joint','two','eleven','double']):
            successes=0;count=0;correct=0
            for z,i in enumerate(test):
                both=True
                for r in range(2):
                    src=y[0,z];dst=y[1+j*2+r,z];order=dst.argmax(-1)
                    lab=[r,r+2,r+8,r+10]
                    keep=[k for k in range(16)if k not in lab]
                    harm=(src.argmax(-1)!=order)
                    fit=all(order[k]==new[i]for k in lab[:2])
                    ask=all(order[k]==new[i]for k in lab[2:])
                    ok=fit and ask and not any(harm[keep]);both=both and ok
                    successes+=int(ok)
                    assert np.allclose(v['edited'][j,z,r],dst[[k^r for k in range(16)]])
                    def rival(x):return max((k for k in range(11)if k not in (new[i],g[i])),key=lambda k:x[k])
                    rr=[rival(dst[k]) for k in lab[2:]]
                    pp=[rival(a) for a in v['forecast'][-1,z,r,:,0]] if j==0 else []
                    correct+=sum(a==b for a,b in zip(rr,pp))
                    w.writerow([i,method,'AB'[r],orig['pairs'][i]['ab'][r]['names'][0],words[g[i]],words[new[i]],int(fit),int(ask),sum(harm[k]for k in keep[:6]),sum(harm[k]for k in keep[6:]),int(ok),*[words[k]for k in rr],*([words[k]for k in pp]if pp else ['','']),' '.join(words[k]for k in order)])
                    total+=1
                count+=int(both)
            assert successes==p[method]['all']['joint']and count==p[method]['all']['two']
            if j==0:assert correct==read(N/'prediction.json')['hs19']['top']
    print('confirmed',total)
    rr=read(N/'rows.json')[408:]
    with (N/'traits.csv').open('w',encoding='utf-8-sig',newline='')as h:
        w=csv.writer(h);w.writerow(['name','trait','truth','genusFold','frame1','frame2','hs8','hs19'])
        for kind,k,j in [('flowering_time',4,11),('leaf_phyllotaxis',2,15)]:
            words=read(N/'words.json')['words'][j-11:j+k-11]
            data=np.load(N/(kind+'.npz'));scores=np.load(N/'capture1/scores.npy')[408:]
            for ix,fold,a,h8,h19 in zip(data['ids'][1:],data['fold'],data['y'],data['p'][1],data['p'][2]):
                w.writerow([rr[ix[0]]['name'],kind,*[words[a].strip(),fold],*[words[x].strip()for x in [*scores[ix,j:j+k].argmax(1),h8.argmax(),h19.argmax()]]])
if __name__=='__main__':main()
