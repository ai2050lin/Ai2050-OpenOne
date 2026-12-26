"""P4666 protocol implementation, local provenance checks."""
from p4665_plan import P, ROOT, code, Q, G, read, write, check_write, sha, Tokenizer, Path, np, time
B = P / 'p4667'
bank = P / 'p4563/material/local/bank.json'
plants = P / 'p4627/design.json'
roles = ['skin','flesh','flower','leaf','order']
if __name__ == '__main__':
    check_write(B,12<<30)
    B.mkdir(exist_ok=True)
    assert not (B/'source.json').exists()
    old = P/'p4665/final.json'
    assert sha(old)=='7952167dbc9117ffebc0ce513df50e76bbeeca8c671633722a6ef6982ed24102'
    for file,digest in read(old)['files'].items():
        assert sha(ROOT/file)==digest,file
    assert sha(plants)==read(P/'p4627/final.json')['files'][plants.relative_to(ROOT).as_posix()]
    source = read(P/'p4665/source.json')
    for file,digest in source.items():
        if 'model-' in file:
            print(time.strftime('%T'),file,flush=True)
        assert sha(ROOT/file)==digest,file
    for file in [old,bank,plants,P/'p4563/final.json',P/'p4627/final.json',Path(__file__)]:
        source[str(file.relative_to(ROOT))]=sha(file)
    write(B/'source.json',source)
