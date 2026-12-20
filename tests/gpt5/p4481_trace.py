"""After the two amplitudes: distinguish origin of readout and propagation error from identity and color specificity."""
import p4481_pulse as pulse
import p4481_source as src0
from p4481_source import (tan,flow,gpu,pred,paths,t0,ctl,sent,th,tr,fresh,lock,fit,p,n,r,LAST,BASE,need,read,save,check_write,
    file_sha,HUES,src,execute,logger,parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,
    Tokenizer,mat,nat,make,dataset,HEAD,base,center,plan_for)
ROOT=BASE/'trace';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='afad244c86004892d43b22c3304fa2c3b26ae08ffbaad10d649636eb1a8e30cf'
RULE=('Post hoc development only. Determine bounds on scalar amplitude prediction by layer for selected site and '
 'answer. No directional claim on these norms. For pre-O head tangent separate Q, K and V; split K+V by selected '
 'site, other name and outside. Signed alignment vs actual pre-O change, not fractions. Contrast color prediction '
 'within paired subjects, impact vs centered 11 group winner changes and declared lexical grouping, and effect '
 'of 9998 restoration in shared pulse conditions. Contrast nominal response and 4x observed smaller response. '
 'Keep earlier thresholds and failures. CPU 600s 1GiB.')
def design():
    return plan_for(__file__,'trace','P4481 输入行影响经过哪些位置，大小剂量和同色配对复算',
       '复用两个剂量找出预测误差增长的范围，拆分注意力键和值的来源。','层间只核幅度，头输出与颜色比较有符号向量，按同色两物做差。',RULE,
       dataset(sent),dict(parent=REF,seed=4475),['p4481_source.py','p4481_predict.py','p4481_pulse.py'],False,range(41),
       'Stored propagation magnitudes, head and color vectors only.')
def prior():
    need(file_sha(pulse.D/'index.json')==REF,'pulse');b.prior(pulse);b.prior(pulse.jvp)
def run(q,s):
    log=logger(D,600);log('start',0,1);save(D/'questions.json',q);log('done',1,1)
def winner(x):
    return np.where((x==x.max(1,keepdims=True)).sum(1)==1,x.argmax(1),-1)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    need(q==read(D/'questions.json'),'inputs')
    P=np.load(pulse.jvp.D/'locked.npz');L=np.load(pulse.D/'level.npy').astype(float)
    obs=center(np.load(pulse.D/'scores.npy'));dy=obs-obs[:,:1]
    fam=np.array([v['family'] for v in q['cases']]);m=np.arange(680)%4<2
    rep={};tab=[];stats=[]
    original=winner(obs[:,0]);actual=np.load(pulse.D/'block34.npz')
    z=f64(actual['z']);dz=z-z[:,:1]
    for r,d in enumerate(pulse.DOSES):
        a=pulse.arm(d);predicted=P['color'][:,0].astype(float)*d
        A=rep[str(d)]={}
        for h in HEAD:
            hkey=str(h);obsH=f64(np.load(pulse.D/f'block{h}.npz')['heads'])
            target=obsH[:,a]-obsH[:,0]
            parts=P['part'+hkey].astype(float).transpose(1,0,2)*d
            query,key,val,kn,vn,ks,vs=parts
            terms=dict(query=query,key=key,value=val,site=ks+vs,name_rest=kn+vn-ks-vs,outside=key+val-kn-vn)
            A[hkey]={k:pulse.proj(x,target,fam) for k,x in terms.items()}
            A[hkey]['step']=pulse.proj(d*P['head'+hkey],target,fam)
        pair=lambda x:(x-x[np.arange(680)^2])[m]
        A['color_joint']=pulse.fit0(pair(dy[:,a]),pair(predicted),fam[m])
        A['z_joint']=pulse.fit0(pair(dz[:,a]),pair(P['unit'][:,0,2]*d),fam[m])
        meas=winner(obs[:,a]);guess=winner(obs[:,0]+predicted);val=(original>=0)&(meas>=0)&(guess>=0)
        ev=(meas!=original)&val;signal=(guess!=original)&val
        A['closed']=dict(n=int(val.sum()),actual=int(ev.sum()),alert=int(signal.sum()),hit=int((ev&signal).sum()),
              exact=int((ev&(guess==meas)).sum()),false=int((~ev&signal).sum()))
        if r:
            A['four']=dict(color=pulse.fit0(dy[:,a],4*dy[:,pulse.arm(.125)],fam),z=pulse.fit0(dz[:,a],4*dz[:,pulse.arm(.125)],fam))
        for l in range(41):
            for key,i,j in [('input',0,0),('answer',2,1)]:
                X=L[:,l,r,i];Y=P['level'][:,l,j].astype(float)*d
                rms=lambda v:float(np.sqrt(np.mean(v**2)))
                stats.append(dict(dose=d,layer=l,place=key,actual=rms(X),estimate=rms(Y),ratio=rms(Y)/max(1e-15,rms(X)),
                       error=rms(Y-X)/max(1e-15,rms(X)),sham=rms(L[:,l,2,i])))
        for j,v in enumerate(q['cases']):
            tab.append(dict(id=v['case_id'],name=v['noun'],dose=d,original=int(original[j]),actual=int(meas[j]),guess=int(guess[j]),
               z=float(dz[j,a]),estimate=float(P['unit'][j,0,2]*d)))
    return rep,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
