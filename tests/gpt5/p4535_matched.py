"""Within-genus source substitution at matched hue, retaining complete two-order trajectories."""
import p4524_base
from p4535_transfer import *
I35=R35/'matched'
def matched35(q,log):
    a=panel28(T35);m=panel28(M34)
    # Same-hue disjoint panel. Requiring both name pairs to be disjoint is symmetric to swaps.
    z=a['same'];i,j=a['pair'][z].T
    need(np.array_equal(m['pair'][m['scope_same']],a['pair'][z])and np.all(m['gold'][i]==m['gold'][j]),'control')
    y=a['true'][z];g=a['gap'][z];valid=a['valid'][z]
    # Exact joint response signature includes a non-reference color AND whether it wins, for BOTH orders.
    diverse=valid.all((1,3))&(((y[:,0]!=y[:,1])|(g[:,0]*g[:,1]<0)).any(-1))
    direct=lambda r,h,v:((r==y)&(h*g>0)&v&valid).all((1,3))
    rows=[];cases=[];pan=dict(pair=a['pair'][z],diverse=diverse)
    source=diverse[:,::-1];identifiable=source&diverse
    for method in ['carry','pooled','letters','output','adjusted','embed','reverse']:
        A,B,C=[a[method+tag][z]for tag in ['Rival','Margin','Valid']]
        own=direct(A,B,C);swap=direct(A[:,::-1],B[:,::-1],C[:,::-1])
        lifted=C.all((1,3))&(((A[:,0]!=A[:,1])|(B[:,0]*B[:,1]<0)).any(-1))
        need(not ((own|swap)&diverse&~lifted).any(),'identical forecasts')
        if method in ['carry','pooled']:
            ctrl='swapped'if method=='carry'else 'swappedPooled'
            need(np.array_equal(A[:,::-1],a[ctrl+'Rival'][z])and np.allclose(B[:,::-1],a[ctrl+'Margin'][z]),'paired swap')
        pan[method]=np.stack([own,swap,lifted],2)
        for t,key in enumerate(['taxon','alias']):
            for name,flag in [('all',np.ones(len(i),bool)),('differentHeld',diverse[:,t]),('differentBoth',identifiable[:,t])]:
                if not flag.any():continue
                mask=m['scope_same'].copy();mask[mask.copy()]=flag
                idx,w=weight34(m,mask)
                x=own[flag,t];b=swap[flag,t]
                values=np.stack([x,b,x.astype(float)-b,lifted[flag,t],x&~b,b&~x,x&b],1)
                summ=w@agg34(values,idx)
                row=dict(scope=name,held=key,method=method,n=len(idx),genera=len(w[0]),families=len(set(m['family'][i[flag]])),
                    hit=int(x.sum()),swapped=int(b.sum()),both=int((x&b).sum()),only=int((x&~b).sum()),other=int((~x&b).sum()))
                for h,k in enumerate(['own','swap','gain','predictDistinct','win','loss','shared']):ci21(row,k,summ[:,h])
                rows.append(row)
    rec=readcsv16(M31)
    for n,(l,r)in enumerate(zip(i,j)):
        row=dict(left=rec[l]['code'],right=rec[r]['code'],color=rec[l]['color'],genus=rec[l]['genus'],family=rec[l]['family'])
        for t,key in enumerate(['A','B']):
            row[key+'distinct']=bool(diverse[n,t])
            for tag in ['carry','pooled','letters','reverse']:
                x,b,v=pan[tag][n,t]
                row[key+tag]='both'if x and b else 'own'if x else 'swap'if b else 'neither'
        cases.append(row)
    archive20(I35,**pan)
    log('same hue',len(i),len(i))
    return dict(n=len(i),distinct=diverse.sum(0).tolist(),both=int(identifiable[:,0].sum()),
      limit='Same hue controls. Swapping predictions keeps the exclusion hue, genus, exposed response distribution and token disjointness unchanged. Any success shared by both assignments does not establish identity. Distinct target subset and both-sided subset are post hoc diagnostics, not selection for training or accuracy claims.'),cases,rows
if __name__=='__main__':stage35(I35,matched35,'Post hoc. Of same-hue successes, how many remain successes after exchanging both predictions? Report differential accuracy and same-name control. Repeated plants, equal genus and family blocks.',[T35],['p4535_transfer.py','p4534_contrast.py'])
