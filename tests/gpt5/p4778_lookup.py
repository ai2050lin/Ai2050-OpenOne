"""Print raw, natural and manipulated values, never read weights or use GPU."""
from p4778_stats import *
def show(i):
    r=rows[i];b=i//256*256;t=i-b;p=np.load(M/f'part{b}.npz')
    print(run,i,r['panel'],'position',len(doc['seq'][i])-1,r['text'],sep='\n')
    print('arm; Gate; Up; z before; z applied; correct; competing; gap; topID')
    for k,key in enumerate(arms):
        op=p['option'][t,k]
        print(key,*[round(float(p[v][k,t]),6)for v in ['gate','up','before','applied']],
              op[idx[i]],op[idx[i]^1],op[idx[i]]-op[idx[i]^1],p['ids'][t,k,0])
if __name__=='__main__':show(int(sys.argv[1]))
