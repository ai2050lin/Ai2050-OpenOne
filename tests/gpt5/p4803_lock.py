from p4803_panel import *
def held(x,a):
    if x['stop']=='limit':return False
    s=x['text'].strip().rstrip('.!?。？！').strip().lower()
    if a['lang']=='zh':
        y=cn[colors.index(a['label'])]
        return s in (y,y+'色')
    return s==a['label'].lower()
def select():
    verify(R/'seal.json');d=read(R/'panel.json');b=data('base')
    ok=[i for i,x in enumerate(b)if held(x,x)and (x['lang']=='zh'or x['lead'].strip().lower()==x['label'].split()[0].lower())]
    nm=lambda j:b[j]['name'];kd=lambda j:b[j]['kind'];y=lambda j:b[j]['label'];form=lambda j:b[j]['form']
    lang=lambda j:b[j]['lang'];tk=lambda j:b[j]['tokens'][0];L=lambda j:len(d['seq'][j]);mg=lambda j:margin(b[j])
    groups=collections.defaultdict(list)
    for j in ok:
        if lang(j)=='en':groups[kd(j),nm(j)].append(j)
    got=[]
    for (k,n),ix in groups.items():
        pool=[j for j in ok if kd(j)==k and nm(j)!=n and lang(j)=='en']
        alt=[j for j in ok if kd(j)!=k and lang(j)=='en']
        zh=[j for j in ok if lang(j)=='zh'] if k=='color' else []
        vals=[]
        for i in ix:
            def pick(p,match=i):
                return min(p,key=lambda j:(form(j)!=form(match),abs(L(j)-L(match)),abs(mg(j)-mg(match)),j),default=-1)
            def controls(m):
                return [j for j in pool if tk(j)==tk(m) and y(j)==y(m)and form(j)==form(m)]
            def other(m):
                return [j for j in pool if y(j).lower().split()[0]!=y(m).lower().split()[0]and form(j)==form(m)]
            same=pick(controls(i));wrong=pick(other(i))
            cross=pick([j for j in alt if tk(j)==tk(i)and {kd(j),k}=={'name','color'}])
            attr=pick([j for j in alt if nm(j)==n])
            for m in ([j for j in ix if i!=j]or [-1]):
                peer=pick(controls(m),m)if m>=0 else -1
                false=pick(other(m),m)if m>=0 else -1
                zh0=pick([j for j in zh if nm(j)==n])
                zhp=pick([j for j in zh if nm(j)!=n and y(j)==y(i)and tk(j)==tk(zh0)and form(j)==form(zh0)])if zh0>=0 else -1
                zhw=pick([j for j in zh if nm(j)!=n and y(j)!=y(i)and form(j)==form(zh0)])if zh0>=0 else -1
                full=min(same,wrong,peer,false)>=0
                val=(not full,cross<0,attr<0,tk(i)!=tk(m)if m>=0 else True,abs(mg(i)-1),i,m)
                vals.append((val,dict(seq=i,fact=m,peer=peer,false=false,same=same,wrong=wrong,cross=cross,attr=attr,zh=zh0,zhPeer=zhp,zhWrong=zhw,full=full)))
        got.append(min(vals,key=lambda v:v[0])[1])
    disc=[i for i,x in enumerate(b)if x['origin']=='seen'and x['kind']=='color'and x['lang']=='en']
    f=np.load(R/'base/trace.npz')
    for k in ('att','mlp'):
        values={str(j):float(np.linalg.norm(f[k+str(j)][disc].std(0)))for j in range(29,36)}
        d[k]=int(max(values,key=values.get));d[k+'Score']=values
    d.update(eligible=ok,receivers=got,srcDiscovery=disc);return d
if __name__=='__main__':
    d=select();print('raw',len(d['eligible']),len(d['receivers']),d['att'],d['mlp'])
    print(collections.Counter((d['rows'][r['seq']]['kind'],d['rows'][r['seq']]['origin'],r['full'])for r in d['receivers']))
    if 'lock'in sys.argv:
        assert not(R/'lock.json').exists();write(R/'test.json',d)
        write(R/'lock.json',links([R/'test.json',R/'base/done.json',R/'seal.json',R/'cross.md',src/'p4803_lock.py',src/'p4803_run.py']))
