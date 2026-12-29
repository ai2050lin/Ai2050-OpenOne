from p4755_panel import *
prior55=R
R=P/'p4756'
if __name__=='__main__':
    check_write(R,14<<30);R.mkdir(exist_ok=True)
    lock={f:h for f,h in read(prior55/'verified.json').items()if f.startswith('models')}
    lock.update(read(prior55/'final.json')['sha256'])
    for k in MODELS:
        root=MODELS[k]
        for f in [*root.glob('*.safetensors'),root/'tokenizer.json',root/'config.json']:assert str(f.relative_to(ROOT)) in lock
    for i,(f,h)in enumerate(lock.items()):
        if i%8==0 or i<34:print(time.strftime('%T'),i+1,len(lock),f,flush=True)
        assert sha(ROOT/f)==h,f
    write(R/'verified.json',lock)
