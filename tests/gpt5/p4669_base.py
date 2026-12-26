"""P4669. Offline input and model verification."""
from p4668_base import B as OLD, P, ROOT, code, Q, G, read, write, check_write, sha, Tokenizer, Path, np, time
B=P/'p4669'
layers=(20,28,34)
if __name__=='__main__':
    check_write(B,42<<30)
    B.mkdir(exist_ok=True)
    previous=OLD/'final.json'
    assert sha(previous)=='3bee1b4738bb853777f985367d9969b852b357bde60347b258724610ccd679a7'
    hashes={**read(OLD/'source.json'),**read(previous)['files']}
    hashes[str(previous.relative_to(ROOT))]=sha(previous)
    for i,(path,digest) in enumerate(hashes.items(),1):
        if i%40==0 or 'model-' in path:
            print(time.strftime('%T'),i,len(hashes),path,flush=True)
        assert sha(ROOT/path)==digest,path
    write(B/'source.json',hashes)
