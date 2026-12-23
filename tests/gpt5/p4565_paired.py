"""Secondary same-owner analysis and independent double-precision native reconstruction."""
from p4565_base import *
def run():
    dest=D/'paired'
    check_write(D,64*2**20);dest.mkdir()
    check(OUT/'groups.json','27e9cc0046c545e99e0590cdf71182256e601f7fe963a8a43d6f4a28c34fc132')
    save(dest/'design.json',dict(time=clock(),script=sha(Path(__file__)),exploratory=True,
      scope='Post-hoc: four original checkpoints selected in P4565. Avoid mixing name panels of different sizes. No fresh evidence.',
      question='Do differences in relative overlap strengthen at gate product relative to preactivation on the same subjects? Compare B19 vs B0 on both sites. Also test assigned column-norm weighting. This is a paired change in metric, not a causal effect of gate or up.',
      samples='All original groups (except descriptive), by position on identical gate, z, write support. No filtering on route. 2000 paired object or family draws. Conditioning on the pre-selected groups of P4563.',
      checks='Direct double-precision reconstruction on held native BF16 via normalized L1 distance, agreement within 2e-6. No thresholding.'))
    g=jsonread(OUT/'groups.json');rol=jsonread(OLD/'audit/local/atlas.json')['rows']
    r=OLD/'capture/local'
    columns=np.fromfile(OLD/'columns/local/norm2.bin',dtype='<f4').reshape(40,17408)
    objects={}
    for layer in [0,7,12,19]:
        for mode in ['gate','z','write']:
            src=r/(('z'if mode=='write'else mode)+str(layer)+'.npy')
            data=np.load(src,mmap_mode='r')
            for pos in (0,1):
                s=((data.view('<u2')[:,pos].astype('<u4')<<16).view('<f4').astype('f8'))**2
                if mode=='write':s*=columns[layer]
                s/=s.sum(-1)[:,None]
                for i,group in enumerate(g['groups']):
                    if group['cluster']=='descriptive':continue
                    case=np.array(group['cases'])
                    def overlap(start):
                        u,v=case[:,:,start],case[:,:,start+1]
                        return (1-.5*np.sum(abs(s[u]-s[v]),axis=-1)).mean(1)
                    a,b=overlap(0),overlap(2)
                    prior=g['slices'][f'{mode}-{pos}-{layer}'][3][i]
                    need(max(abs(a.mean()-prior[2]),abs(b.mean()-prior[3]))<2e-6,'double precision')
                    target=objects.setdefault((i,pos),{})
                    target[mode,layer]=a-b
                del s
        print(clock(),layer,'reconstructed',flush=True)
    output=[]
    for (i,pos),item in objects.items():
        group=g['groups'][i]
        labels=[rol[c[0][0]]['family'if group['cluster']=='family'else'obj']for c in group['cases']]
        names,u=np.unique(labels,return_inverse=True);k=len(names)
        draws=np.random.default_rng(4565).multinomial(k,np.ones(k)/k,2000)[:,u]
        def report(name,arr):
            lo,hi=np.quantile((draws@arr)/draws.sum(1),[.025,.975])if k>=5 else(None,None)
            output.append(dict(group=group['key'],pos=pos,name=name,n=len(labels),clusters=k,delta=arr.mean(),lo=lo,hi=hi,positive=int((arr>0).sum())))
        for b in [0,7,12,19]:
            report(f'product_minus_gate_B{b}',item['z',b]-item['gate',b])
            report(f'weighted_minus_product_B{b}',item['write',b]-item['z',b])
        report('product_B19_minus_B0',item['z',19]-item['z',0])
    with(dest/'changes.csv').open('x',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=output[0].keys());w.writeheader();w.writerows(output)
    save(dest/'index.json',dict(state='completed',files={p.name:sha(p) for p in dest.iterdir()},end=clock()))
if __name__=='__main__':run()
