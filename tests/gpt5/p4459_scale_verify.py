"""P4459 audit. Reuse the four-run CPU readback and verify the scale addendum independently."""
from types import SimpleNamespace
import p4459_verify as prev
import p4459_scale as s
from p4459_run import ROOT,Path,src,a,t,read,need,np,file_sha,check_write,FRAME,rms

def main():
    check_write(ROOT,2**30)
    original=ROOT/'verification.json'
    need(file_sha(original)=='cf27c8dc1a9031d9496d510c668b0564a715c13bba01922f4e38753979d3cab4','parent')
    parent=read(original)
    need(parent['script']==file_sha(Path(prev.__file__)) and file_sha(ROOT/'paths.csv')==parent['table'],'receipts')
    need(parent['runs']==[prev.manifest(m) for m in [prev.m,prev.c,prev.h,prev.g]],'four inputs')
    s.main(SimpleNamespace(action='verify'))
    runs=parent['runs']+[prev.manifest(s)]
    obs=prev.tab(s.D/'cases.csv')
    arms=prev.tab(prev.g.D/'cases.csv')
    lookup={r['case_id']:r for r in arms}
    need(len(lookup)==len(obs)==1600,'coverage')
    scores=read(s.D/'conclusion.json')['frames']
    pairs=a.frozen.read_pairs()
    out=[]
    for label,idx in FRAME.items():
        group=[r for r in obs if r['frame']==label]
        need([r['case_id'] for r in group]==[arms[j]['case_id'] for j in idx],'ids')
        for r in group:
            v=lookup[r['case_id']]
            need(float(r['actual'])==float(v['shared_in_M'])-float(v['000_M']),'baseline')
        ref=scores[label]
        row=dict(frame=label,stable=ref['stable'],scale=ref['frame_scale'],case_median=ref['median_case'])
        for method,key in [('zero',None),('fixed','fixed'),('frame','template'),('case','individual')]:
            e=[float(z['actual'])-(float(z[key]) if key else 0) for z in group]
            err=[]
            for left,right in pairs:
                need(left%2==right%2,'matching')
                for j in (0,2):
                    u,v=4*(left//2)+left%2+j,4*(right//2)+right%2+j
                    need(group[u]['role']==group[v]['role'] and group[u]['order']==group[v]['order'],'alignment')
                    err.append(e[u]-e[v])
            sub=ref['scores'][method]
            need(abs(rms(np.array(err))-sub['paired'])<1.e-10 and abs(rms(np.array(e))-sub['M'])<1.e-10,'pair errors')
            row[method+'_D']=sub['gap']
            row[method+'_pair']=sub['paired']
        row['gain']=1-row['case_D']/row['frame_D']
        row['two_criteria']=row['gain']>=.1 and row['case_pair']<=.75*row['zero_pair']
        need(row['two_criteria']==ref['passed'],'decision')
        out.append(row)
    src.write_csv(ROOT/'scales.csv',out)
    a.freeze(s.ROOT/'verification.json',dict(runs=runs,script=file_sha(Path(__file__)),parent=file_sha(original),
             summary=file_sha(ROOT/'scales.csv'),scope='Five local runs. Observed prompts only. Not a targeted edit.'))
    print('verified',file_sha(s.ROOT/'verification.json'))
if __name__=='__main__':main()
