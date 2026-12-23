import json,re,sys
sys.path.append('../../text');sys.path.append('../../src')
from lab import zh
L=lambda f:{h['id']:h for h in map(json.loads,open('../../synth/'+f))};M=L('asc.jsonl');Q=L('asc.qw_0.jsonl')
def ed(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        p,d[0]=d[0],i
        for j,y in enumerate(b,1): p,d[j]=d[j],min(d[j]+1,d[j-1]+1,p+(x!=y))
    return d[-1]
Z=lambda t:zh(re.sub('[^\u4e00-\u9fff]','',t));e=n=0
for i,m in M.items():
    if m['lang']=='zh': r=Z(m['text']);e+=ed(r,Z(Q[i]['hz']));n+=len(r)
W=lambda t:re.findall("[a-z']+",t.lower());a=b=0
for i,m in M.items():
    if m['lang']!='zh': r=W(m['text']);a+=ed(r,W(Q[i]['hz']));b+=len(r)
print('大识别模型 纯中文音节错误率 %.1f 英文词错误率 %.1f'%(100*e/n,100*a/b))
for i in list(M)[:200:25]: print(M[i]['text'],'|',Q[i]['hz'])
