import paths
import json,re,os
R=paths.R+'runs/full1/'
from ana_ed import ed
def f(s):
    s=re.sub(r'^([zcs])h',r'\1',s); return re.sub(r'ng$','n',s)
for n in('aishell1','thchs','aishell1_noisy','thchs_noisy','a3new'):
    H=[json.loads(l) for l in open(R+f'hyp_{n}.jsonl')]; t=sum(len(h['ref']) for h in H)
    a=sum(ed(h['ref'],h['hyp']) for h in H);b=sum(ed([*map(f,h['ref'])],[*map(f,h['hyp'])]) for h in H)
    L=lambda lo,hi:(lambda q:round(100*sum(ed(h['ref'],h['hyp']) for h in q)/max(1,sum(len(h['ref']) for h in q)),2))([h for h in H if lo<=len(h['ref'])<hi])
    print(n,'SER %.2f 忽略前后鼻音平翘舌 %.2f 按句长 <8:%s 8-15:%s >15:%s'%(100*a/t,100*b/t,L(0,8),L(8,16),L(16,99)),flush=True)
