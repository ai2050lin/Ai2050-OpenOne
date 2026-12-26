from p4632_facts import *
def main():
    check_write(D,1<<30)
    data=read(D/'pool.json');sy=collect('screen1',data);ty=collect('confirm1',data)
    u=read(D/'facts.json')
    rows=[];old=read(B/'design.json')
    seen={o['names'][0]for p in old['pairs']for o in p['objects']}
    for q in u['facts']:
        if q['tag']!='000':continue
        a,b=q['ids']
        row={'genus':q['genus'],'first':q['first'],'bothStrong':all(data[i]['strong']for i in (a,b)),
             'citrin':any('citrin'in data[i]['names'][0].lower() for i in (a,b)),
             'sameLength':len(data[a]['rows'][0]['ids'])==len(data[b]['rows'][0]['ids'])}
        for j,i in enumerate((a,b)):
            z=data[i];h=np.vstack([sy[i][:,0],ty[i][:,0]])
            gap=np.diff(np.sort(h)[:,-2:],axis=1).flatten()
            assert (h.argmax(-1)==z['gold']).all()
            k='AB'[j];row.update({k:z['names'][0],k+'code':z['id'],k+'color':hues[z['gold']],k+'alias':(z['names']+[''])[1],k+'seen31':z['names'][0] in seen,k+'margin_min':float(gap.min()),k+'margins':' '.join('%.4f'%x for x in gap)})
        rows.append(row)
    with (D/'stable-flower.csv').open('w',encoding='utf-8-sig',newline='')as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print([r for r in rows if r['bothStrong']])
    print('pairs',len(rows),'first',sum(r['first']for r in rows),'citrin',sum(r['citrin']for r in rows))
if __name__=='__main__':main()
