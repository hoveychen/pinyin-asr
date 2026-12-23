"""inf.py RUN: 只出识别结果(参考标签里词表外音节用占位, 不参与推理)"""
import sys,json,numpy as np
run=sys.argv[1]; sys_sets=sys.argv[2:]; sys.argv=sys.argv[:1]
import train as T,torch
R=T.R
class O:
    def rd(s,d): return s.b[d['off']:d['off']+d['n']]
c=torch.load(R+f'runs/{run}/last.pt',map_location='cuda'); a=c['args']; T.setlab(a.get('lab','')); net=T.Net(len(T.VOC),a['d'],a['L'],e=a['e'],p=0).cuda(); net.load_state_dict(c['ema'])
for n in(sys_sets or ('syn','synreal','syn_noisy','synreal_noisy')):
    o=O(); o.b=np.memmap(R+f'data/{n}.bin','<i2','r'); o.x=[json.loads(l) for l in open(R+f'data/{n}.jsonl')]
    for d in o.x:
        for s in d['syl']: T.ID.setdefault(s,1)
    print(run,n,len(o.x),'%.2f'%T.evaluate(net,o,out=R+f'runs/{run}/hyp_{n}.jsonl'),flush=True)
