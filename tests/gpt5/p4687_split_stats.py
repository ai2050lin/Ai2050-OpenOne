"""Factorial attribution for the supplementary two prefix segments."""
from p4687_stats import *
def compute(tag):
    z=dict(np.load(B/(tag[0]+'s')/'split.npz'))
    i=z['rec']
    assert len(i)%4==0
    g=lambda k:centered(z[k+'1']-z[k+'0'])
    base=g('0000')
    parts={key:g(code)-base for key,code in zip(['nameK','nameV','name','postK','postV','post','full'],['1000','0100','1100','0010','0001','0011','1111'])}
    parts['interaction']=parts['full']-parts['name']-parts['post']
    parts['nameKV']=parts['name']-parts['nameK']-parts['nameV']
    effects={key:rms(y)for key,y in parts.items()}
    effects['diff']=effects['name']-effects['post']
    effects['v_k']=effects['nameV']-effects['nameK']
    choices=np.array([r['source']for r in read(B/f'{tag}_test.json')])
    joint=np.ones(len(i),bool)
    for model in models:
        q=np.load(B/model[0]/'arms.npz')['natural'].argmax(1)==choices
        joint&=q[i]&q[i^1]
    res={k:{key:boot(y,mask)for key,y in effects.items()}for k,mask in dict(all=i>=0,new=i>=576,second=i%4>=2,dual=joint&(choices[i]!=choices[i^1])).items()}
    # Energy shares across all cache backgrounds (exclude constant component)
    values=np.stack([g(f'{j:04b}')for j in range(16)])
    e=np.array([energy(sum(values[j]*(-1)**((j&a).bit_count()) for j in range(16))/16)for a in range(16)])
    assert np.allclose(energy(values).mean(0),e.sum(0),atol=1e-7)
    res['energy']={key:boot(e[bits].sum(0),i>=0,e[1:].sum(0))for key,bits in dict(name=[4,8,12],post=[1,2,3],both=[j for j in range(16)if j//4 and j%4]).items()}
    with (B/f'{tag}_segments.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f)
        w.writerow(['index','donor','endExclusive','joint',*effects])
        w.writerows(zip(i,z['donor'],z['stop'],joint,*effects.values(),strict=True))
    write(B/f'{tag}_segments.json',res)
    print(tag,res['all'],res['energy'])
if __name__=='__main__':
    for tag in sys.argv[1:]or models:compute(tag)
