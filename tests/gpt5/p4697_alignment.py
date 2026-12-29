"""Choose a depth by recovery on a discovery subset, before scoring all other subsets."""
from p4697_predict import *
from p4694_mechanism import ratio,ci,compare,dot,assessment,error,win,gap,competition,measure
windows=['end12','end6','end0']
def get(tag):
    folder=R/tag[0]
    old.verify(R/'seal.json')
    for k,h in read(folder/'done.json').items():assert sha(folder/k)==h
    doc=read(R/f'{tag}.json')
    f=read(folder/'sealed.json')
    for k,h in f['hashes'].items():assert sha(folder/k)==h
    assert (folder/'sealed.json').stat().st_mtime < (folder/'arms.npz').stat().st_mtime
    assert max(read(folder/'audit.json')['errors'].values())<.005
    log=(folder/'progress.log').read_text('utf8')
    assert log.index(' B13 ')<log.index(' locked ')<log.index(' B14 ')
    return doc,dict(np.load(folder/'arms.npz')),dict(np.load(folder/'blind.npz'))
def masks(i):
    first=(i//4%2==0);pick=i//8%3==0
    return first&pick,~first&~pick
def select(tag):
    doc,z,p=get(tag)
    i=np.array(doc['edges'])[:,0]
    select,hold=masks(i)
    def delta(k):return center(z[k][select])-center(z['base'][i[select]])
    ref=delta('dynamic')
    scores={k:float(1-((delta(k)-ref)**2).sum()/(ref**2).sum())for k in windows}
    pick=max(scores,key=scores.get)
    return dict(tag=tag,selection=pick,discovery=scores,groups=int(select.sum()//12),hold=int(hold.sum()//12),
        stamp=time.strftime('%F %T'),data=sha(R/tag[0]/'arms.npz'))
if __name__=='__main__':
    for tag in sys.argv[1:] or MODELS:
        rec=select(tag)
        f=R/(tag+'_choice.json')
        if not f.exists():write(f,rec)
        else:assert read(f)['selection']==rec['selection']
        print(rec)
