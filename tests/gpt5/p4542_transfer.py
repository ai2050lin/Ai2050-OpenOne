"""Predict whether the early representations from one name transfer to the two-head effect of another name."""
from p4542_base import *
from p4541_law import kernel,gram
from p4531_recover import arr31
SPEC=dict(goal='Predict the natural centered 11-score F and separately actual centered two-head deletion response Y=H-F of target. Source name same or other register, NP2. Target NP2, then PN4 without refit. Neither H nor F of evaluation target is ever a cross-name input.',
 split='736 pilot species paired by subject excluding first 12. Train both directions separately with NP2. Family-disjoint old eval species, full P4540 within genus primary and same pairs; secondary restrict both species to zero exact token intersection between scientific and alias, on each. No new generalization claim.',
 features='Fixed centered ridge sum of group kernels, lambda=1 per P4541. Compare character bigrams, name char/word/token length, mean raw embedding, name-end h0,4,8,12,20, span mean h12; separately condition on source F (no F on F for same register), test h12 on top. Source F includes all prior path/output and is not an early feature. Same-name source trajectory is a reference. Swap the pair names as signed control.',
 decision='Genus-balanced relative squared error on within-genus differences. Need positive R, gain over form + mean embedding >.05 and lower gain >0 for both target names and both orders, also in zero name-token overlap subset. Conditional predicted Y must also improve over form+embedding+F when including F. 4000 family bootstrap, descriptive. No search or partial credit across endpoints. No label input.')
def train(d,write):
    P=fields('pilot');X=fields('eval');m=X['meta'];n=P['meta']
    T=np.arange(12,len(n['subject'])).reshape(-1,2)
    require(T.shape==(736,2)and np.all(n['subject'][T[:,0]]==n['subject'][T[:,1]])and
        (n['order'][T]==0).all()and (n['register'][T]==np.arange(2)).all() and not set(n['family'][T.ravel()])&set(m['family']),'train')
    s,pairs=grids(X);require(s.shape==(943,2,2),'test')
    q=meta()[1];seq=[v['ids'][v['start']:v['pos'][0]+1]for v in q]
    offset=np.r_[0,np.cumsum(list(map(len,seq)))]
    both=np.r_[n['qid'][T.ravel()],m['qid'][s[:,:,0].ravel()]]
    ids=np.unique(both);lk=np.full(len(q),-1,int);lk[ids]=np.arange(len(ids))
    tokens=[set(v) for v in seq];disjoint=np.array([not tokens[a]&tokens[b] for a,b in m['qid'][s[:,:,0]]])
    nohit=np.zeros(len(m['qid']),bool);nohit[s]=disjoint[:,None,None]
    feats={}
    checked_states()
    src=BASE/'p4531/capture/local'
    for l in (0,4,8,12,20):
        y=oldstates(ids,l);feats['h'+str(l)]=unpack(y).astype(np.float32)
        if l in [0,12]:
            key='span'+str(l)
            require(sha(src/(key+'.npy'))==read(src/'index.json')['files'][key+'.npy'],key)
            a=arr31(key)
            require(np.array_equal(y,a[offset[ids+1]-1]),'aligned')
            feats['span'+str(l)]=np.array([unpack(a[offset[i]:offset[i+1]]).mean(0)for i in ids],np.float32)
        print(now(),'reused',l,flush=True)
    results=[];pred={}
    for reg in [0,1]:
        for via in ['cross','same']:
            source_reg=1-reg if via=='cross' else reg
            ti=T[:,source_reg];te=s[:,source_reg,0];target=T[:,reg]
            v,w=lk[n['qid'][ti]],lk[m['qid'][te]]
            require(min(v.min(),w.min())>=0,'index')
            length=lambda z,e:np.array([[len(a),len(a.split()),len(seq[b])] for a,b in zip(z['name'][e],z['qid'][e])],float)
            groups=dict(char=kernel(n['name'][ti],m['name'][te]),size=gram(length(n,ti),length(m,te)),F=gram(P['f'][ti],X['f'][te]))
            for key,data in feats.items():groups[key]=gram(data[v].astype(float),data[w].astype(float))
            base=['char','size','span0']
            vs=dict(form=base[:2],emb=base,**{k:base+[k] for k in feats if k!='span0'},given=base+['F'],given12=base+['F','h12'])
            Y=np.concatenate([P[k][target] for k in ['Y','f']],1);avg=Y.mean(0);models={}
            for label,terms in vs.items():
                g,u=[sum(groups[k][i]for k in terms) for i in [0,1]]
                fit=u@np.linalg.solve(g+np.eye(736),Y-avg)+avg
                if via=='same'and 'F'in terms:fit[:,11:]=0 # not a permitted F prediction
                pred[str(reg)+via+label]=fit
                tmp=np.zeros((len(m['qid']),22));tmp[s[:,reg,:]]=fit[:,None,:];models[label]=np.split(tmp,2,axis=1)
            for o in [0,1]:
                for pool,full in pairs.items():
                    ab=full[:,:,reg,o]
                    for filt in ['all','disjoint']:
                        a,b=(ab if filt=='all'else ab[nohit[ab].all(1)]).T
                        f=m['family'][a];g=m['genus'][a];agg=group(f,g)
                        if len(set(f))<10:continue
                        for h,k in enumerate(['Y','f']):
                            y=X[k][a]-X[k][b];e=sq(y)
                            delta={tag:z[h][a]-z[h][b]for tag,z in models.items()}
                            err={tag:sq(z-y)for tag,z in delta.items()}
                            for tag,z in delta.items():
                                if via=='same'and h==1 and tag.startswith('given'):continue
                                named='given'if tag.startswith('given')else 'emb'
                                row=dict(target=k,reg=reg,order=o,source=via,pool=pool,mask=filt,predictor=tag,ref=named,pairs=len(a),families=len(set(f)),genera=len(set(g)))
                                ratios(row,agg,R=(e-err[tag],e),gain=(err[named]-err[tag],e),swap=(e-sq(z+y),e),signed=(dot(z,y),e))
                                results.append(row)
            print(now(),reg,via,'done',flush=True)
    check41(d,'transfer.csv',results,write)
    pack(d,'prediction.npz',dict(index=s,disjoint=disjoint,**pred),write)
if __name__=='__main__':
    p=protocol('transfer',SPEC,['transfer'],['rank'])
    p['code']['p4531_recover.py']=sha(HERE/'p4531_recover.py')
    calc(p,train)
