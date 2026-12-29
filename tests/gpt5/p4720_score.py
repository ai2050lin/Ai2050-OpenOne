"""Per-receiver loss, genus-balanced for plant outcomes. Fixed empirical centering before clustered bootstrap."""
from p4720_predict import *
from p4720_pairs import *
def pruned(a,which):
    r=response(a['plant'])
    return r-response(a['common'][which:which+12])[:,:,None,None]
def within(z):
    return z-z.mean(0)-z.mean(3,keepdims=True)+z.mean((0,3),keepdims=True)
def losses(z):
    return (z**2).reshape(len(z),-1).sum(1)
def reg(z):
    return boot(len(z))@losses(z)
def ratio(x,y):
    return ci(1-reg(x-y)/reg(y))
def stages(tag):
    a=np.load(verified(tag,'basis')/'test.npz')
    b=np.load(verified(tag,'validate')/'test.npz')
    f=np.load(R/(tag+'_pred.npz'))
    y=outputs(b,'profile')[80:];unit=outputs(a,'profile')
    result={}
    for i in ['all',0,1,2,3]:
        sl=slice(None) if i=='all'else slice(i,i+1)
        obs=y[:,:,sl];sse=reg(obs)
        z={}
        for k in ['local','back','flat']:
            pred=f[k][80:,:,sl]
            z[k]=ci(np.sqrt(reg(obs-pred)/sse))
            z[k+'Cos']=ci(boot(80)@cos(pred,obs).reshape(80,-1).mean(1))
        for k in ['flat','back']:
            z['beat'+k]=ci((reg(obs-f[k][80:,:,sl])-reg(obs-f['local'][80:,:,sl]))/sse)
        for k in ['early0','early8','early14']:
            pred=f[k][:,:,sl]
            z[k]=ci(1-reg(obs-pred)/reg(obs-f['prior'][:,:,sl]))
            z[k+'Int']=ratio(within(pred),within(obs))
        z['localInt']=ratio(within(f['local'][80:,:,sl]),within(obs))
        z['passCal']=bool(z['local'][2]<.1 and min(z['beatflat'][1],z['beatback'][1])>0)
        result[str(i)]=z
    sens=(unit[80:]**2).mean((0,1,3)).sum(-1)
    # signed inner product with all-layer sum; also per layer contribution to signed total
    total=unit[80:].sum(2)
    signed=(unit[80:]*total[:,:,None]).sum((1,3,4))
    norm=(total**2).sum((1,2,3))
    contributions=boot(80)@signed/(boot(80)@norm)[:,None]
    result['layer']=dict(rms=np.sqrt(sens).tolist(),fraction=[ci(x)for x in contributions.T],
      align=cos(unit[80:],total[:,:,None]).mean((0,1,3)).tolist())
    return result
def cluster_error(y,p,gen):
    def sums(tensor):
        # receiver, order, naming, object, color
        return joint(group((tensor**2).mean((1,2,4)),gen))
    return 1-sums(y-p)/sums(y)
def dc_fold(y,fold):
    z=y.copy()
    for i in range(5):
        ix=fold==i;z[:,:,:,ix]=within(y[:,:,:,ix])
    return z
def evaluate(tag):
    a=np.load(verified(tag,'basis')/'test.npz')
    b=np.load(verified(tag,'validate')/'test.npz')
    f=np.load(R/(tag+'_pred.npz'));fold=f['fold']
    assert (fold[u]==fold[v]).all()
    oldd=pruned(a,0);new=pruned(b,80)
    pair=np.concatenate([oldd,new])
    # old-group common at rows 0..11, new-group at rows 80..91
    ma=masks(a)
    measure=relation(new)
    res=dict(qualification=behavior(a),alignment={k:summarize(measure,w) for k,w in ma.items()},
             first=summarize(relation(oldd),ma['all']))
    vv=a['raw'].astype(float).reshape(12,2,D,-1)
    vv=(vv-vv.mean(2,keepdims=True)).transpose(1,2,0,3).reshape(2,D,-1)
    res['directV']=summarize(relation(vv[None,None]),ma['all'])
    vals={}
    def diff(z):
        z=z[:,:,:,u]-z[:,:,:,v]
        return z-z.mean(0)
    obs=dc_fold(new,fold)
    for k in ['plant0','plant8','plant14','plantV']:
        h=dc_fold(f[k],fold)
        vals[k]=cluster_error(obs,h,g)
        vals[k+'Gap']=cluster_error(diff(new),diff(h),g[u])
        if k=='plant14':
            # duplicate both orientations of each controlled edge, then swap within each
            yy=np.concatenate([obs[:,:,:,u],obs[:,:,:,v]],axis=3)
            pp=np.concatenate([h[:,:,:,u],h[:,:,:,v]],axis=3)
            gp=np.tile(g[u],2)
            vals['matched']=cluster_error(yy,pp,gp)
            vals['wrong']=cluster_error(yy,np.roll(pp,len(u),axis=3),gp)
    vals['beatEmbed']=vals['plant14']-vals['plant0']
    vals['beatWrong']=vals['matched']-vals['wrong']
    res['forecast']={k:ci(z) for k,z in vals.items()}
    res['forecastPass']=all(res['forecast'][k][1]>0 for k in ['plant14','beatEmbed','beatWrong','plant14Gap'])
    res['stages']=stages(tag)
    write(R/f'{tag}_score.json',res)
    with (R/f'{tag}_edges.csv').open('w',encoding='utf-8-sig',newline='')as fh:
        w=csv.writer(fh);w.writerow(['genus','i','j','A','alias_A','B','alias_B','color','stable','true','wrong','advantage','differenceCos'])
        for i,(l,r)in enumerate(zip(u,v)):
            w.writerow([g[l],ids[l],ids[r],*plants[l]['names'],*plants[r]['names'],colors[gold[l]],bool(ma['strict'][i]),*measure[:,i].mean(0)])
    return res
if __name__=='__main__':
    old.verify(R/'plan2.json')
    for tag in MODELS:
        if (R/'validate'/tag[0]/'done.json').exists():
            b=evaluate(tag)
            print(tag,b['qualification']['independent'],b['alignment']['all']['adv'],b['stages']['all']['local'],b['forecast']['plant14'])
