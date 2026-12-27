"""Explore contribution of the recipient versus the borrowed component."""
from p4686_metrics import *
def analyze_split(tag):
    root=B/(tag[0]+'s')
    for f,h in read(root/'done.json').items():assert sha(root/f)==h
    doc=read(B/f'{tag}_test.json')
    src=np.array([r['source']for r in doc])
    dst=np.array([r['goal']for r in doc])
    mask=src!=dst
    data=dict(np.load(root/'arms.npz'))
    stats={k:score(v.astype(float),src,dst)for k,v in data.items()}
    def shift(key):return stats[key]['margin'][mask]-stats['half']['margin'][mask]
    out={}
    shifts={}
    for label,keys in [('A',['a0','a1']),('B',['b0','b1']),('equalA',['recipient']),('equalB',['donor0','donor1']),('both',['other0','other1'])]:
        shifts[label]=np.mean([abs(shift(key)) for key in keys],0)
        out[label]=dict(mae=interval(shifts[label]),changed=float(np.mean([stats[key]['win'][mask]!=stats['half']['win'][mask]for key in keys])))
    for prefix in ['','equal']:
        out[prefix+'gap']=interval(shifts[prefix+'A']-shifts[prefix+'B'])
    out['interaction']=interval(np.mean([abs(shift('other'+i)-shift('a'+i)-shift('b'+i))for i in '01'],0))
    write(B/f'{tag}_split.json',out)
    print(tag,out,flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]or models:analyze_split(tag)
