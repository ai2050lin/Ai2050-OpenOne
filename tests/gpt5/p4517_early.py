"""Predict output score shift using states strictly before B34, no use of actual final readout of source."""
from p4517_trace import *
E17=BASE17/'early'
def early17(q,log):
    m,z,full,base,alt,lens=layout17()
    with np.load(TR17/'local'/'projection.npz')as f:
        G=f['gamma'];raw=f['raw'];norm=f['norms'];measured=f['measured']
    p=read(D17/'questions.json');ids={x['j']:i for i,x in enumerate(p)}
    new=full[:,0][:,[1,4]];old=base[:,0]
    h=np.vectorize(ids.get)(new);k=np.vectorize(ids.get)(old)
    continuous=zero16(z[:,:11].astype(float));original=continuous[new]-continuous[old]
    common=continuous[full[:,1][:,[1,4]]]-continuous[base[:,1]]
    # Target never used in the feature calculation. Each comparison uses opposite prompt layout.
    groups=bygen17(m);multi=[j for j,v in enumerate(m['a'])if ' 'in v['common']]
    commonGroups=bygen17(m,multi)
    lengths=[len(p[i]['spans']['N'])for i in h[:,0]]
    peer=[min((r for r,v in enumerate(m['a'])if r!=j and v['genus']==m['a'][j]['genus']),key=lambda r:(abs(lengths[j]-lengths[r]),m['a'][r]['code'])) for j in range(len(h))]
    windows={'hs20_27':list(range(20,28)),'hs28_32':list(range(28,33)),'hs33':[33],'hs34':[34],'mid34':[]}
    defs={'u9998':[0],'u7339':[1],'two':[0,1],'oldTwo':[2,3],'controls':[6,7],'others':[4,5]}
    fulls=[];comparisons=[];conclusion={}
    for i,(label,layers) in enumerate(windows.items()):
        if layers:
            # 2*l is hs[l], before attention. Apply B34 rows out of position as a diagnostic.
            r=raw[np.array(layers)*2]*norm[np.array(layers)*2,:,None,None]
            z0=(r[:,:,0]*expit(r[:,:,0])*r[:,:,1]).mean(0)
            static=lens[layers,:,3].astype(float).mean(0)
        else:
            z0=measured[:,2].astype(float)
            static=lens[34,:,3].astype(float)
        change=z0[h]-z0[k]
        feats={name:(change[:,:,idx]@G[idx])[:,::-1]for name,idx in defs.items()}
        feats['wrongTwo']=feats['two'][peer]
        feats['lens']=zero16(static[new]-static[old])[:,::-1]
        for mode,group,t0,cols in [('taxon',groups,original,list(range(11))),('otherColors',groups,original,list(range(9))),
                ('common',commonGroups,common,list(range(11)))]:
            targets=zero16(t0[:,:,cols])
            vals={};betas={}
            for tag,x in feats.items():
                u=zero16(x[:,:,cols])
                R,beta,_=predict17(u,targets,group)
                vals[tag]=R;betas[tag]=beta
                if tag=='two' and mode=='taxon':
                    for j,v in enumerate(m['a']):
                        fulls.append(dict(window=label,taxon=v['taxon'],family=v['family'],genus=v['genus'],beta=float(beta[j]),
                          z9998NP=float(change[j,0,0]),z9998PN=float(change[j,1,0]),z7339NP=float(change[j,0,1]),z7339PN=float(change[j,1,1]),
                          energy=float(np.mean(targets[j]**2)),mse=float(np.mean((targets[j]-beta[j]*u[j])**2))))
            for name,R in vals.items():
                row=dict(scope=mode,window=label,method=name,meanBeta=float(betas[name].mean()))
                for key,val in [('R',R),('vsLens',R-vals['lens']),('vsWrong',R-vals['wrongTwo']),('vsControls',R-vals['controls'])]:
                    row[key],row[key+'Lo'],row[key+'Hi']=ci17(val)
                comparisons.append(row)
            test=vals['two']
            conclusion[mode+'_'+label]=bool(test[0]>.10 and ci17(test)[1]>0 and all((test-v)[0]>.05 and ci17(test-v)[1]>0 for k0,v in vals.items()if k0 in ['lens','wrongTwo','controls','oldTwo','others']))
        log(label,i+1,5)
    return dict(twoGate=conclusion),fulls,comparisons
if __name__=='__main__':stage17(E17,early17,dict(scope='Post hoc stress test chosen after B34/7339 appeared, not confirmation. 616 species. Predict 11-score scientific-minus-genus increment on opposite layout from frozen B34 gate and up rows applied to original earlier answer states including local normalization. Multiply before window averaging. Weight readout uses static mean token rows per color times final gamma times down. No source final activation, secant, reference colors or actual scores in features. mid34 uses actual product, compared against hs34 lens. Single nonnegative gain held out by family. Score 1-SSE/TSS0. CIs conditional on the candidate. Do not promote chosen pair to confirmed status.',
   controls='Use exactly two columns from 9998/7339 vs 8362/15391,1703/14017 and largest/random. Nearest congeneric length-matched subject, frozen lens and singletons. Drop white and yellow together and re-center nine remaining scores, and predict common name minus tail on multiword common names. Require R>.1, gain >.05 lower>0 vs pair controls, wrong and lens. No threshold or window tuning after fit. CPU 900s 512MiB.'),[G17,L17,U17,TR17],['p4517_account.py','p4517_scores.py','p4517_units.py','p4517_native.py','p4517_trace.py'])
