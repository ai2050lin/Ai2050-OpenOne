import p4764_retry as runner
import p4764_extra as panel
if __name__=='__main__':
    assert panel.sys.argv[1:]==['qwen']
    for f,h in panel.read(panel.mainR/'seal.json').items():assert panel.sha(panel.ROOT/f)==h
    runner.R=panel.R
    runner.match=panel.match
    runner.N=len(panel.read(panel.R/'rows.json'))
    runner.go('qwen')
