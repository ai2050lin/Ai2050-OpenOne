"""P4460 prespecified first-token counts. Distinguish exact ID, tie and colour category changes."""
from p4460_verify import ROOT,src,check_write,file_sha,u,FRAME,np,need,read,a,tab,Path

def main():
    check_write(ROOT,2**26)
    need(read(ROOT/'verification.json')['runs'][-1]['index']==file_sha(u.D/'index.json'),'P4460 proof')
    q=read(u.D/'questions.json')
    colors=q['design']['colors']
    color={el:k for k,grp in enumerate(q['design']['choices']) for el in grp}
    scores={}
    for key in u.ARMS:
        if key in u.OLD:
            scores[key]=np.concatenate([u.load_data(v,key)['scores'] for v in u.PANELS])
        else:
            panels=[]
            for v in u.PANELS:
                with np.load(u.D/(v[0]+'_'+key+'.npz')) as f:panels.append(f['scores'])
            scores[key]=np.concatenate(panels)
    for key,s in scores.items():
        need(s.shape==(1600,16) and np.all(s[:,13]>=s[:,14]),'scores')
    rows=[]
    detail=tab(u.D/'cases.csv')
    for variant,s in scores.items():
        for i,row in enumerate(detail):
            c=color.get(int(s[i,11]))
            out='tie' if s[i,13]==s[i,14] else 'noncolour' if c is None else colors[c]
            need(row[variant+'_answer']==out,'top ID vs category')
    for name,ix in FRAME.items():
        for key in 'ZC':
            for kind,ref,both,up,gate in [('alone','base',key+'11',key+'10',key+'01'),
             ('with8',key+'00o','full',key+'10o',key+'01o'),('vs9','base','full',key+'11',key+'00o')]:
                s,t,p,q0=[scores[tag][ix] for tag in [ref,both,up,gate]]
                seen=(s[:,13]>s[:,14])&(t[:,13]>t[:,14])
                changed=s[:,11]!=t[:,11]
                different=seen&changed
                def recovery(d):return int((different&(d[:,11]==t[:,11])&(d[:,13]>d[:,14])).sum())
                rows.append(dict(frame=name,unit=9998 if key=='Z' else 15391,condition=kind,n=len(ix),
                      unique_both=int(seen.sum()),all_argmax_changes=int(changed.sum()),unique_changes=int(different.sum()),
                      first_recovers=recovery(p),second_recovers=recovery(q0)))
    path=ROOT/'token_ids.csv'
    src.write_csv(path,rows)
    a.freeze(ROOT/'token_verification.json',dict(verification=file_sha(ROOT/'verification.json'),
          script=file_sha(Path(__file__)),table=file_sha(path),cases=len(detail),arms=len(scores)))
    print('verified',file_sha(ROOT/'token_verification.json'))

if __name__=='__main__':main()
