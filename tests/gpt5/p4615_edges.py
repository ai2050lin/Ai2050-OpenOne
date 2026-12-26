from p4615_atlas import *
from p4615_score import *
def main():
    check_write(T,1<<23)
    v=np.load(T/'CD.npz')
    r=read(T/'causal.json')
    arms=read(T/'causal1/design.json')['arms']
    s=np.load(T/'causal1/scores.npy')[:,:,12:]
    err=(centers(s-s[:1])**2).mean(-1)
    k=np.load(T/'qwen_kernel.npz')
    rows=[];route=[]
    rescue=np.load(good(T/'rescue1')/'scores.npy')
    re=(centers(rescue-rescue[:1])**2).mean(-1)
    g=read(T/'groups.json')
    for j in range(14,20):
        for key in ['candidate','active','random']:
            for h in g[str(j)][key]:
                route.append([j,h,'visible_name_KV','post_name_query','P_name @ V_name','joint_set_only',key,{'candidate':'H','active':'Ha','random':'Hr'}[key]])
    table('directed','block head source destination operation scope group arm',route)
    for i,p in enumerate(pairs[12:]):
        for t,q in enumerate([1,3]):
            for f in [0,1]:
                for h in [0,1]:
                    a=2*f+h;ri=i+12
                    for j,arm in enumerate(v['names']):
                        idx=arms.index(arm)
                        c=v['c'][j,t,i,f,h];d=v['d'][j,t,i,f,h]
                        rows.append([ri,p['family'],p['ab'][h]['id'],p['ab'][1-h]['id'],q,f,arm,int(r['ok'][ri]),c,d,c+d,c-d,k['cos'][ri,0,0,f*3+t+1],k['pred'][ri,0,h,f*3+t+1],err[idx,t,i,a],re[3,t,i,a],re[6,t,i,a],re[7,t,i,a],re[8,t,i,a],re[9,t,i,a]])
    table('network','pair family teacher neighbor q form arm pass8 C D teacher_change neighbor_change old_cos old_base_D_pred unedited_mse M_otherQ_mse end_same end_wrong end_alias end_wrongAlias',rows)
    print(len(rows),len(route))
if __name__=='__main__':main()
