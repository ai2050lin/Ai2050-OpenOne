"""Check how an extra tail token shifts BF16 prefix numerics. Offline verification only."""
import p4457_ending as e
from p4457_run import ROOT,src,read,need,f64,np,file_sha,check_write

def main():
    check_write(ROOT,256*2**20)
    for path in [e.D,e.prior.D]:
        need(file_sha(path/'index.json') in {x['index'] for x in read(ROOT/'verification.json')['runs']},'manifest')
    old=e.prior.D/'test'
    ix=np.arange(640).reshape(80,8)[:,4:].reshape(-1)
    info=read(e.D/'conclusion.json')
    lines=[]
    for first in (0,8,16,24,32,40):
        fname=f'states_{first:02d}.npz'
        for path,folder in [(e.D,e.D),(old,e.prior.D)]:
            key=(path/fname).relative_to(folder).as_posix()
            need(read(folder/'index.json')['files'][key]==file_sha(path/fname),'state identity')
        with np.load(e.D/fname) as f,np.load(old/fname) as g:
            x=f['states'][:,:,:3]
            y=g['states'][:,ix,:3]
        total=info['prefix'][str(first)]
        need([int(np.count_nonzero(x!=y)),x.size]==total[:2],'count')
        for layer in range(len(x)):
            for pos in range(3):
                a=f64(x[layer,:,pos])
                b=f64(y[layer,:,pos])
                lines.append(dict(hs=first+layer,readout=pos,
                    rows_changed=int((a!=b).any(1).sum()),count=len(a),
                    delta_norm_over_short_norm=float(np.linalg.norm(a-b)/np.linalg.norm(b)),
                    max_abs=float(abs(a-b).max())))
    need(all(row['rows_changed']==0 for row in lines[:3]),'embedding mismatch')
    src.write_csv(ROOT/'prefix_check.csv',lines)
    print('verified',file_sha(ROOT/'prefix_check.csv'),sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file()))

if __name__=='__main__':main()
