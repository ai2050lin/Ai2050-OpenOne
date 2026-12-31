from p4766_qg import *
import p4766_qg as Q
def build():
    first=read(R/'glm_rows.json')
    used={first[i]['source']for a in read(R/'glm/freeze.json')['pairs']['nonArticle']for i in a}
    allowed={r['source']for r in first}-used
    source=pq.read_table(mmlu,columns=['question','subject','choices']).to_pylist()
    tk=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    rows=[];seen={tuple(x)for x in read(R/'glm.json')['seq']}
    for f in (old,lastR,prior64,previous):
        for r in read(f/'rows.json'):
            z=r['text'];z=z.get('glm','')if isinstance(z,dict)else z
            if len(z)<140:seen.add(tuple(tk.encode(z).ids))
    for i in sorted(allowed):
        v=source[i];cand=[]
        for line in [v['question'],*v['choices']]:
            w=line.split()
            for j in range(4,min(len(w),13)):
                x=' '.join(w[:j])
                if not re.fullmatch("[a-zA-Z0-9 ,'.?-]+",x)or not re.fullmatch('[A-Za-z]+',w[j]):continue
                seq=tk.encode(x).ids
                if tuple(seq)in seen or len(seq)>16 or tk.encode(x+' '+w[j]).ids[:len(seq)]!=seq:continue
                rank=w[j-1].lower()not in 'would should will can must could may not has have was had been most likely between which who following are is of'.split()
                cand.append((rank,abs(len(seq)-9),x,w[j],seq))
        count=0
        for _,_,x,y,seq in sorted(cand):
            if tuple(seq)in seen:continue
            seen.add(tuple(seq));rows.append(dict(task='natural',text=x,answer=y,family=str(i),source=i,subject=v['subject']))
            count+=1
            if count==2 or len(rows)==4096:break
        if len(rows)==4096:break
    Q.R=R/'extra';Q.R.mkdir(exist_ok=False);Q.encode('glm',rows)
    fs=[Path(__file__),Q.R/'glm.json',Q.R/'glm_rows.json',R/'glm/freeze.json',R/'protocol.md',R/'seal.json']
    write(Q.R/'seal.json',dict(read(R/'seal.json'),**{str(f.relative_to(ROOT)):sha(f)for f in fs}))
    write(Q.R/'reason.json',dict(before=time.strftime('%F %T'),nFirst=len(used)//2,why='Below 50. Single supplementary panel before scoring effects. Other cutpoints from unpaired sources only. Exact same design, report separately then pool by unique source. Conditional supplement is not an independent replication.'))
if __name__=='__main__':
    if 'build'in sys.argv:build()
    else:
        import p4766_run as main
        main.R=R/'extra';main.go('glm')
