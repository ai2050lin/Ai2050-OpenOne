"""Read core audit and independently verify the part-contrast supplement."""
from p4498_base import *
import p4498_split as sp,p4498_read as rd
from p4496_verify import eq,restore
CORE='1a79b7b781f2fef26126bc8b02fd859f1599b6c4afdde025a5b437c55c1191f6'
def main():
    wide.disk(BASE)
    a=read(BASE/'audit.json')
    need(file_sha(BASE/'audit.json')==CORE and file_sha(HERE/'p4498_verify.py')==a['script'],'core')
    for tag,rec0 in a['stages'].items():
        root=BASE/tag
        need(file_sha(root/'preflight.json')==rec0['receipt'] and file_sha(root/'plan.json')==rec0['plan'] and
            file_sha(root/'local/index.json')==rec0['index'] and src.inventory(root/'local')==read(root/'local/index.json')['files'],'core '+tag)
    checkmod(rd,sp.PAR)
    extra=restore(sp)
    need(a['stages']['read']['end']<=extra['start'] and a['stages']['read']['index']==sp.PAR,'order')
    rows=lines(sp.D);rep=read(sp.D/'conclusion.json');count=0
    for k,r in rep.items():
        data=[x for x in rows if x['case'].rsplit('_',1)[0]==k]
        need(len(data)==85,'case')
        for name in sp.tk.METHODS:
            score=1-sum(x[name]**2 for x in data)/sum(x['zero']**2 for x in data)
            eq(score,r[name]['R'][0]);count+=1
        if k.endswith('_diff'):
            eq(rep[k[:-4]+'mean']['product']['R'][0]-r['product']['R'][0],r['product']['sharedAdvantage'][0]);count+=1
    a.update(core=CORE,core_script=a['script'],script=file_sha(HERE/'p4498_complete.py'),bytes=a['bytes']+extra['bytes'])
    a['stages']['split']=extra;a['counts']['split']=count
    dest=BASE/'complete.json'
    if not dest.exists():save(dest,a)
    need(read(dest)==a,'manifest')
    print(parent.now(),a['counts'],a['bytes'],file_sha(dest))
if __name__=='__main__':main()
