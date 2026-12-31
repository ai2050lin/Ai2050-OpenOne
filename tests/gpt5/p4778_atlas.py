"""Native rows for P4778. No reselection. Restore to the damaged state itself, not to a group mean."""
from p4778_stats import *
import p4778_stats as d
def table(name,items):
    with (release/name).open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
def rms(x):return float(np.sqrt(np.mean(np.sum(x*x,-1))))
def proj(a,b):return float((a*b).sum()/max(1e-14,(b*b).sum()))
def cos(a,b):return float((a*b).sum()/max(1e-14,((a*a).sum()*(b*b).sum())**.5))
def natural(node,y):
    # 64 x map x order x cue x position x channels
    result=[]
    for tag in ['new','old']:
        x=y[panel==tag].astype(float).reshape(64,2,2,2,2,-1)
        z=x[:,:,:,:,0]-x[:,:,:,:,1];z[:,:,1]*=-1
        T=(z[:,0]+z[:,1])/2;C=(z[:,0]-z[:,1])/2
        for h,label in enumerate(names2):
            u,v=T[:,:,h],C[:,:,h]
            ue,ve=u.mean(1),v.mean(1)
            den=rms(u)**2+rms(v)**2
            result.append(dict(node=node,panel=tag,form=label,rawRMS=rms(x[:,:,:,h]),
                topicRMS=rms(u),codeRMS=rms(v),topicEven=rms(ue)**2/den,codeEven=rms(ve)**2/den,
                topicCross=cos(ue,T[:,:,1-h].mean(1)),codeCross=cos(ve,C[:,:,1-h].mean(1)),
                topicEvenMean=float(ue.mean())if ue.shape[-1]==1 else '',codeEvenMean=float(ve.mean())if ve.shape[-1]==1 else ''))
    return result
def atlas():
    d.load_data();check_write(R,1<<30);release.mkdir(exist_ok=True)
    lock=read(prev/'main/lock.json')
    allnodes=[];effects=[];breaks=[];surface=[]
    for l in range(14,21):
        nat=lock[str(l)]
        allnodes+=natural(f'B{l}/H{nat["H"][0][0]}/preO',join(str(l)+'H'))
        for branch in 'GUM':
            data=join(str(l)+branch)
            for c,uid in enumerate(nat['M'][0]):
                allnodes+=natural(f'B{l}/U{uid}/{branch}',data[:,c:c+1])
    observed=[('B17/H24/before',d.ent.transpose(1,0,2))]
    for k,y in [('G',d.G),('U',d.U),('before',d.Z),('applied',d.applied)]:
        observed.append(('B18/U10857/'+k,y.T[:,:,None]))
    for k in ['edge21','edge28','gate31','up31','z31']:
        x=join(k,1)
        if k.startswith('edge'):observed.append(('B21/H15'if k=='edge21'else'B28/H0',x))
        else:observed.extend((f'B31/U{uid}/{k}',x[:,:,n:n+1])for n,uid in enumerate(anchor))
    for node,x in observed:
        if node.startswith(('B21','B28','B31')):allnodes+=natural(node,x[0])
        for tag in ['new','old']:
            for h,label in enumerate(names2):
                i=a[(panel==tag)&(mode==h)]
                opposite=x[0,i^1]-x[0,i]
                for k,arm in enumerate(arms):
                    dx=x[k,i]-x[0,i]
                    effects.append(dict(node=node,panel=tag,form=label,arm=arm,deltaRMS=rms(dx),
                      relativeToFlip=proj(dx,opposite),cosToFlip=cos(dx,opposite),
                      meanChange=float(dx.mean())if dx.shape[1]==1 else '',margin=float(d.m[i,k].mean()),ok=int(d.hit[i,k].sum())))
    for tag in ['new','old']:
        for h,label in enumerate(names2):
            i=a[(panel==tag)&(mode==h)]
            for arm in ('15','15ctl','15to17self','15to17peer','17','17ctl','both','bothctl'):
                k=j(arm);ds=d.S[i,k]-d.S[i,0];du=d.U[i,k]-d.U[i,0]
                x=ds*d.U[i,0];y=d.S[i,0]*du;z=ds*du;v=d.Z[i,k]-d.Z[i,0]
                dev=float(abs(v-x-y-z).max());assert dev<.002
                breaks.append(dict(panel=tag,form=label,arm=arm,S_abs=float(abs(x).mean()),U_abs=float(abs(y).mean()),joint_abs=float(abs(z).mean()),total_abs=float(abs(v).mean()),S_proj=proj(x,v),U_proj=proj(y,v),joint_proj=proj(z,v),error=dev))
            for p in range(64):
                group=i[slot[i]==p]
                for w in windows:
                    v=[float(d.m[group,j(w+r)].mean())for r in ('00','01','10','11')]
                    surface.append(dict(panel=tag,form=label,slot=p,window=w,m00=v[0],m01=v[1],m10=v[2],m11=v[3],D=v[1]-v[2]))
    for f,v in [('native.csv',allnodes),('response.csv',effects),('branches.csv',breaks),('windows.csv',surface)]:table(f,v)
    par=base/'p4777/llama.json'
    write(release/'llama.json',dict(run=run,parent=dict(path='../p4777/llama.json',sha=sha(par)),weights=read(R/'verified.json'),
        evidence={k:sha(R/k)for k in ['diagnostic/done.json','diagnostic_seal.json','seal.json','protocol.md','case_results.jsonl','conclusion.json','audit.json','strict.json']},
        layers={str(l):lock[str(l)]for l in range(14,21)},position='last colon, first prediction',arms=spec,
        target='B18/10857',peer='B18/2496',upstream=['B15/H8','B17/H24'],downstream=anchor))
if __name__=='__main__':atlas()
