"""Reciprocal, same-genus challenges. Identity matching versus model knowledge."""
import p4524_base
from p4532_transfer import *
B32=R32/'siblings'
def pairs32(q,log):
    m=panel28(M32);u=idx32();r,n=samples29();o=readcsv16(M32);s=panel28(F32)
    pairs=np.array([(a,b)for a in range(164)for b in range(a+1,164)
       if (r[a]['family'],r[a]['genus'])==(r[b]['family'],r[b]['genus'])])
    i,j=pairs.T
    need(len(i)==262 and np.array_equal(m['train'][i],m['train'][j]),'paired design')
    same=n['gold'][i]==n['gold'][j];both=n['six'][i]&n['six'][j]
    cut=m['offsets'];seq=m['tokens']
    def st(x):return set(seq[cut[x]:cut[x+1]])
    def plain(k,a,b):
        Q=st(u[k,a,0])|st(u[k,b,0]);G=set()
        for d in range(3):
            if d!=k:G.update(st(u[d,a,0])|st(u[d,b,0]))
        return not Q&G
    clean=np.array([[plain(k,a,b)for a,b in pairs]for k in range(3)])
    lens=np.diff(cut)[u[:,:,0]]
    equal=lens[:,i]==lens[:,j]
    suffix=np.array([r[a]['epithet']=='True'for a in range(164)])
    panels=dict(pair=pairs,clean=clean,same=same,lengthMatch=equal);rows=[];cases=[]
    for h,method in enumerate(METHODS32):
        L=s[method]
        # For every input compare both candidates without knowing the color.
        E=np.stack([L[k][:,u[k]].transpose(1,0,2)for k in range(3)])
        x=E[:,i,i]-E[:,i,j];y=E[:,j,j]-E[:,j,i]
        G=np.stack([x,y],2);panels[method]=G
        ok=(G>1.e-7).all((2,3));joint=ok.all(0)
        for z,(a,b)in enumerate(pairs):
            cases.append(dict(method=method,code=r[a]['code'],other=r[b]['code'],family=r[a]['family'],
                evaluation=bool(not m['train'][a]),same=bool(same[z]),bothSix=bool(both[z]),commonClean=bool(clean[2,z]),
                joint=bool(joint[z]),**{role+suffix0:val for k,role in enumerate(ROLE32)for suffix0,val in
                    [('A',G[k,z,0].min()),('B',G[k,z,1].min()),('hit',bool(ok[k,z]))]}))
        for pool,mask in [('evaluation',~m['train'][i]),('full',np.ones(len(i),bool))]:
            for k,name in enumerate(ROLE32+['joint']):
                for group,region in [('all',mask),('same',mask&same),('different',mask&~same),
                   ('bothSix',mask&both),('changedLast',mask&~suffix[i]&~suffix[j])]+([]if k==3 else
                   [('clean',mask&clean[k]),('sameLength',mask&equal[k]),('cleanLength',mask&clean[k]&equal[k])]):
                    z=joint if k==3 else ok[k]
                    rows.append(dict(pool=pool,method=method,role=name,group=group,n=int(region.sum()),
                         genera=len({(r[a]['family'],r[a]['genus'])for a in i[region]}),families=len({r[a]['family']for a in i[region]}),
                         paired=int((region&z).sum()),pairedSix=int((region&z&both).sum())))
        log(method,h+1,len(METHODS32))
    archive20(B32,**panels)
    return dict(limit='Pairwise is strictly weaker than full-gallery ranking and does not ensure targeting. No token overlap compares the union over both held names to all four support names. Equal length in tokenizer units. Pairs share subjects.'),cases,rows
if __name__=='__main__':
    stage32(B32,pairs32,'Same genus, both candidates must rank correctly in each order for each omitted name. Both correct in ALL three rotations for joint. Register-specific zero overlap across all four edges, matched token lengths, neither epithet retained, same vs different color. Compare to both originally six correct. Not a filter on model inputs.',[M32,F32],['p4532_transfer.py'])
