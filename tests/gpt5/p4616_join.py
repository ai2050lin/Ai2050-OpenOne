from p4616_analysis import *
def main():
    check_write(Z,1<<25)
    cond=['roles','transfer','late']
    groups=[read(Z/(k+'.json')) for k in cond]
    scores=[np.load(valid(k+'1')/'scores.npy').astype(float)[:,:,:8] for k in cond]
    loss=[sq(center(y-y[:1])).transpose(1,2,0)for y in scores]
    sh=np.load(Z/'contribution.npy')
    pred=np.load(Z/'pred.npz')['prediction'][-1,test];target=np.load(Z/'true_M.npy')[test]
    z=np.load(Z/'terms.npz')
    assert len(list(csv.reader(open(Z/'units.csv',encoding='utf-8-sig'))))==769
    checks={}
    for k in ['capture','roles','transfer','late']:
        d=valid(k+'1')
        p=read(d/'plan.json')
        assert p['lock']==sha(Z/'lock.json')
        for f,h in p['code'].items():assert sha(Z.parent.parent/f)==h
        checks[k]=read(d/'check.json')
    assert np.isfinite(np.load(Z/'roles1/norms.npy')).all()
    delta=loss[2].mean(1)
    replay=np.zeros_like(sh)
    for path in itertools.permutations(range(4)):
        a=0
        for b in path:
            c=a+2**b
            replay[:,b]+=(delta[:,c]-delta[:,a])/24
            a=c
    assert np.allclose(replay,sh)
    colors=[s[0].strip()for s in read(R/'qwen.json')['names']]
    cases=[];out=[];per=[];strat=strata()
    def packed(name,r,u,l,b,p):
        return [name,*[np.round(v,7).tolist()for v in [np.array(r)[6:10],np.array(u)[[1,2,3,4,5,6,7]],np.array(l)[[1,2,4,8,14,15]],np.stack([b,p],axis=-1).flatten()]]]
    for s,mask in strat.items():
        tables=[v[s]['mse']for v in groups]
        for j,table in enumerate(tables):
            assert np.allclose(table,summary(loss[j][mask].mean(1),test[mask]))
        b,p=[np.sqrt(summary((x[mask]**2).mean(1),test[mask]))for x in [target,pred-target]]
        cases.append(packed(s,*tables,b,p))
    for j,i in enumerate(test):
        a,b=orig['pairs'][i]['ab']
        row={'pair_index':i,'family':a['family'],'latinA':a['names'][0],'nameA':a['names'][1],'latinB':b['names'][0],'nameB':b['names'][1],'flower':colors[g[i]],'goal':colors[n[i]],**{key:int(m[j])for key,m in strat.items()}}
        for c,v in enumerate(loss):
            for h,m in enumerate(v[j].mean(0)):row[cond[c]+'_'+(str(h)if c==2 else groups[c]['design'][h])]=m
        for h,d in enumerate(sh[j]):row['shapley_'+groups[2]['design'][h]]=d
        for q in range(2):
            for k in range(2):
                for key,d in [('M',target),('Mhat',pred),('strength',z['scale'][test]),('orientation',z['angle'][test])]:
                    row[f'{key}_q{[1,3][q]}_{["latin","common"][k]}']=d[j,q,k]
        out.append(row)
        cases.append(packed(f"{i} · {a['names'][1]} / {b['names'][1]}",*[v[j].mean(0)for v in loss],np.sqrt(np.mean(target[j]**2,0)),np.sqrt(np.mean((pred[j]-target[j])**2,0))))
        for m in range(8):
            h=14*i+2+m;r=rr[h]
            t={'row_index':h,'pair_index':i,'id':r['id'],'form':r['form'],'q':r['q'],'flower':colors[g[i]],'natural':colors[scores[0][0,j,m].argmax()]}
            for c,v in enumerate(loss):
                for b,mag in enumerate(v[j,m]):
                    field=cond[c]+'_'+(str(b)if c==2 else groups[c]['design'][b])
                    t[field]=mag;t[field+'_winner']=colors[scores[c][b,j,m].argmax()]
            per.append(t)
    for f,rows in [('pairs',out),('items',per)]:
        with open(Z/(f+'.csv'),'w',encoding='utf-8-sig',newline='')as stream:
            w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    checks['permutationMaxErr']=float(abs(sh-replay).max())
    checks['powerSumMaxErr']=max(float(abs(np.array(v['all']['mse'])-np.array(v['all']['parts']).sum(-1)).max())for v in groups)
    write(Z/'audit.json',checks);write(Z/'views.json',cases);print(checks,cases[0],cases[len(strat)])
if __name__=='__main__':main()
