"""P4454 report excerpts. All illustrative selections are post hoc; no new trials or revised decisions."""
import csv
import p4454_contract as c
import p4454_follow as follow
import p4454_review as review
from p4454_contract import read,need,np,file_sha,Path,freeze


def main():
    review.main()
    q=read(c.DEST/'questions.json')
    rows=q['cases']
    with (c.OUT/'responses.csv').open(encoding='utf-8-sig') as f:
        tab=list(csv.DictReader(f))
    need([r['case_id'] for r in rows]==[r['case_id'] for r in tab],'row alignment')
    choices=q['design']['choices']
    tokens=sum(choices,[])
    names=['base','off','off7339','off15287','drop3','keep9998','keep7339','keep15287','gate','up','both','drop51','rescue']
    sub=[]
    for ft in ['00','01','10','11','0','1']:
        for group in ['white','other']:
            sel=[r for r,x in zip(tab,rows,strict=True) if r['frame_phrase'].startswith(ft) and x['role']==1
                 and x['gold']>=0 and (r['gold']=='white')==(group=='white')]
            was=[r for r in sel if r['base_answer']==r['gold']]
            for k in names:
                def ok(r):return r[k+'_answer']==r['gold']
                bad=[r for r in was if not ok(r)]
                triple=[r for r in was if r['drop3_answer']!=r['gold']]
                sub.append(dict(frame_phrase=ft,inner_reference=group,arm=k,n=len(sel),correct=sum(map(ok,sel)),
                   base_correct=len(was),base_nouns=len({r['noun'] for r in was}),
                   retained=len(was)-len(bad),lost=len(bad),lost_nouns=len({r['noun'] for r in bad}),
                   lost_to_wrong_colour=sum(r[k+'_answer'] in q['design']['colors'] for r in bad),
                   lost_to_tie=sum(r[k+'_answer']=='tie' for r in bad),
                   lost_to_noncolour=sum(r[k+'_answer']=='noncolour' for r in bad),
                   lost_in_triple=len(triple),correct_among_triple_losses=sum(map(ok,triple)),
                   other_losses_among_triple_survivors=sum(r['drop3_answer']==r['gold'] for r in bad)))
    green,white=13250,5782
    need(green in choices[q['design']['colors'].index('green')] and
         white in choices[q['design']['colors'].index('white')],'token roles')
    selected=[i for i,r in enumerate(rows) if r['item']==8 and r['role'] in (0,1)]
    detail=[]
    for k in names:
        d=c.DEST if k in c.ARMS else follow.DEST
        with np.load(d/(k+'.npz'),allow_pickle=False) as f:
            v=f['raw'].astype(float)
            s=f['scores']
        for i in selected:
            r=tab[i]
            w,g=v[i,tokens.index(white)],v[i,tokens.index(green)]
            if r[k+'_answer'] in ['green','white'] and int(r[k+'_top']) in [green,white]:
                need(s[i,13]>s[i,14] and max(w,g)==s[i,13] and
                     int(s[i,11])==(white if w>g else green),'strict winner')
            detail.append(dict(case_id=r['case_id'],noun=r['noun'],part=r['part'],arm=k,
                first=r[k+'_answer'],unique_token_or_tie=r[k+'_top'],white5782=w,green13250=g,
                white_minus_green=w-g,first_minus_second=float(s[i,13]-s[i,14])))
    outputs={key:review.audit.export(key,t) for key,t in [('inner.csv',sub),('apple.csv',detail)]}
    result=dict(parent=file_sha(c.OUT/'status.json'),script=file_sha(Path(__file__).resolve()),tables=outputs,
        limits='Post-hoc examples only. 0 or 1 pools both wordings for that instruction. '
               'Cohorts use baseline accuracy only. Triple losses and new losses must both be shown. '
               'Green versus white is an illustration; the preregistered contrast is red versus white.')
    freeze(c.OUT/'examples.json',result)
    print(outputs)


if __name__=='__main__':main()
