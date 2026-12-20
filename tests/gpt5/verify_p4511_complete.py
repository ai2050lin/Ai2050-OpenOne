"""Check the final follow-up by direct score contrasts. Keep all earlier manifests immutable."""
from verify_p4511_profile import *
def main():
    q=prep();ix=check_run(q)
    score=BS/'local';index=read(score/'index.json');p=read(BS/'offline_plan.json')
    need(index['plan']==file_sha(BS/'offline_plan.json')==digest(p) and index['files']==src.inventory(score) and
         p['code']==file_sha(HERE/'verify_p4511_profile.py') and p['spec']['parent']==ix['plan'],'profile')
    raw=np.load(BD/'scores.npz');t=np.load(T11/'scores.npz');r=read(score/'conclusion.json')
    checks=0
    for mode in ['native','tail32']:
        x=color(raw[mode]);y=color(t[mode])
        for j,fr in enumerate(FRAMES):
            for h,part in enumerate(['flower','fruit']):
                def signal(z,k,g):
                    pos=j*680+np.arange(85)[:,None]*8+4*k+np.arange(4)
                    a=g*4+2*(k^h)
                    return z[pos,a+1]-z[pos,a]
                total=signal(x,1,0)-signal(x,0,0)
                for k,order in enumerate(['first','last']):
                    def eff(z,g):return (signal(z,k,g)-signal(z,k,0))*(1-2*k)
                    s=r['panels']['_'.join([mode,fr,part,order,'ten'])]
                    for i in range(1,4):
                        eq(score0(total,eff(x,i)),s['state'+str(23+i)]['R'][0]);checks+=1
                    for tag,v in [('total',total),('terminal',eff(y,3))]:
                        for key,pred in [('rest',eff(x,5)),('roll',eff(x,6)),('profile',eff(x,7)),('single',eff(y,4))]:
                            u=s[tag+'_'+key]
                            eq(score0(v,eff(x,4)),u['R'][0]);eq(score0(v,pred),u['simple'][0]);checks+=2
    f=BASE11/'final.json'
    item=dict(phase=4511,scope=SCOPE11,receipt=None,complete=REF,checks=checks,script=file_sha(Path(__file__)),
          basis=file_sha(BD/'index.json'),basisScore=file_sha(score/'index.json'),anchors=ix['anchors'])
    if not f.exists():save(f,item)
    need(read(f)==item,'final')
    print(parent.now(),checks,file_sha(f))
if __name__=='__main__':main()
