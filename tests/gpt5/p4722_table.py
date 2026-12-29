"""Portable per-genus effects. Missing labels remain explicit."""
from p4722_score import *
def build():
    masks=[]
    for tag in MODELS:
        a=np.load(R/tag/'behavior.npz')
        keep=a['correct'][:,:2].all(axis=(1,2,3))
        masks.append(keep)
    flags=a['flags']
    with (R/'atlas.csv').open('w',encoding='utf-8-sig',newline='')as h:
        c=csv.writer(h);c.writerow(['model','genus','phase_subset','species_A','species_B','source','target','target_values','both_names_all_ok','block','group_overlap','normA','normB','product_cosine','removal_squared','transfer_squared_error','reverse_squared_error','alias_squared_error','wrong_squared_error'])
        for n,tag in enumerate(MODELS):
            folder=R/tag
            f=np.load(folder/'test.npz')
            for k in [int(i[6:])for i in f.files if i.startswith('scores')]:
                gs=np.load(folder/f'groups{k}.npz');norm=gs['lengths']
                shared=read(folder/'independent.json')[str(k)]['overlap']
                sq=np.load(folder/f'square{k}.npy')
                for i,p in enumerate(pairs):
                    for a,b in itertools.product(range(4),repeat=2):
                        vals=sq[:,i,a,b]
                        c.writerow([tag,p['g'],'train' if dev[i] else 'held',*[x['n'] for x in p['pair']],a,b,['unknown','equal','distinct'][flags[i,b]],int(masks[n][i,b]) if dual[i] and flags[i,b] else '',k,shared[a][b],*norm[a,i,:,b],f['branch'][k,1,i,a,b],*vals[:3],*(vals[3:5] if dual[i] else ['',''])])
    out={}
    for tag,mask in zip([*MODELS,'common'],[*masks,np.all(masks,axis=0)]):
        out[tag]=[dict(g=p['g'],stable=mask[i].tolist(),values=flags[i].tolist())for i,p in enumerate(pairs) if validset[i] and dual[i]and mask[i].any()]
    write(R/'qualifications.json',out)
    for tag in out:print(tag,len(out[tag]),[sum(v['stable'][k] and v['values'][k]==2 for v in out[tag]) for k in range(4)])
if __name__=='__main__':build()
