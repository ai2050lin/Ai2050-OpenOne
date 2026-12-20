"""Restore metadata where two keys for prediction baselines shadowed IDs in the legacy CSV."""
from p4515_shuffle import *
NAMED=R15/'named'
def reconcile(q,log):
    result,rows,table=shuffle15(q,log)
    need(result==book(PERM),'unchanged statistics')
    source=csv14(PERM)
    for r,t in zip(rows,source,strict=True):
        tag,genus,family=r['case'].split('_')
        need(t['case']==r['case'] and float(t['genus'])==r['genus'] and float(t['family'])==r['family'],'recover')
        for key,label in [('genus',genus),('family',family)]:
            for suffix in ['','Expected','Lift']:
                r['pred_'+key+suffix]=r.pop(key+suffix)
            r[key]=label
    return result,rows,table
if __name__=='__main__':stage15(NAMED,reconcile,dict(fix='Report taxonomy fields under family and genus, controls under pred_family and pred_genus. Restore names from the saved unique case ID and require identical statistics.'),[A15,G15,F15,PERM])
