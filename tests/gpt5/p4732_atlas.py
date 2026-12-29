"""Native unit catalogue and descriptive transfer diagnostics."""
from p4732_score import *
def atlas(tag):
    d=R/tag
    o=read(R/(tag+'.json'));rr=o['rows'][256:]
    q=np.array([r['split']=='new'for r in rr])
    a=read(d/'arms.json')
    D=np.load(d/'discover.npz');U=np.load(d/'units.npz');F=np.load(d/'forecast.npz');S=np.load(d/'scores.npz')
    names=['natural','partV','part','name','both','background','early','late']
    z=U['g']*U['u'];proj=D['projection'].T
    # direct ranking only. Actual outputs are independently recorded at group level.
    with (R/(tag+'_units.csv')).open('w',encoding='utf8',newline='')as fh:
        w=csv.writer(fh)
        w.writerow(['rank','block','unit','train_score','train_rms','max_column','min_column','skin_mean','flesh_mean','new_h14_rmse','new_mean_rmse','train_peak_example',*['column_'+v for v in vocab[:11]],*['rms_change_'+v for v in names[1:]]])
        for i,k in enumerate(D['ix']):
            base=z[0,q,i];p=proj[i]
            ex=np.argmax(abs(D['trainZ'][:,k]))
            w.writerow([i+1,o['model']['blocks']-6,k,D['score'][k],D['rms'][k],vocab[p.argmax()],vocab[p.argmin()],base[::2].mean(),base[1::2].mean(),*[np.sqrt(np.mean((base-F[key][q,i])**2))for key in ('h14','mean')],o['rows'][ex]['text'],*p,*np.sqrt(np.mean((z[1:,q,i]-base)**2,axis=1))])
    toks=S['tokens'][:,:,0];nat=toks[0]
    L=S['logits'].astype(float);wd=L[:,:,9]-L[:,:,4]
    def cut(p,k):return toks[a.index(p)]!=k
    facts={}
    for arm in ('off32','part','name','both'):
        loss=cut(arm,nat)&q
        facts[arm]={'lost':int(loss.sum())}
        for sub in (['fill_mean','fill_h0','fill_h8','fill_h14','true'] if arm=='off32' else [arm+x for x in ['mean','h14','True','Active']]):
            wrong=cut(sub,nat)
            facts[arm][sub]=[int((loss&~wrong).sum()),int((~loss&wrong&q).sum())]
    # Signed paired change attribution for the native neuron group, exact Gate × Up identity.
    g,u=U['g'][:,:,:32].astype(float),U['u'][:,:,:32].astype(float)
    effects={}
    for b,key in enumerate(names[1:],1):
        gate=((g[0]-g[b])*(u[0]+u[b])/2)@U['columns'].T
        up=((u[0]-u[b])*(g[0]+g[b])/2)@U['columns'].T
        total=gate+up
        assert abs(total-(z[0,:,:32]-z[b,:,:32])@U['columns'].T).max()<.002
        effects[key]=dict(gateShare=float((gate[q]*total[q]).sum()/sq(total[q]).sum()),shift=float(np.sqrt(sq(total[q]).mean())))
    m=wd[:,376:380]
    feats={'flips':facts,'route':effects,'apple':{}}
    for j in range(376,380):
        feats['apple'][rr[j]['part']]=dict(gate=float(U['ag'][0,j]),up=float(U['au'][0,j]),product=float(U['ag'][0,j]*U['au'][0,j]),perRoute=(U['ag'][:,j]*U['au'][:,j]).tolist(),nextTokens=toks[:,j].tolist())
    write(R/(tag+'_detail.json'),feats)
    print(tag,facts['off32'],facts['both'],[round(effects[k]['gateShare'],3) for k in ['part','name','both']])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:atlas(tag)
