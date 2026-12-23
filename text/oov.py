"""词典外英文词 -> ARPAbet 或 LETTERS(按字母念) , 由 LLM 标注 -> oov.json"""
import subprocess,json,re
from concurrent.futures import ThreadPoolExecutor
import cmudict
PH={p for p,_ in cmudict.phones()}; W=open('oov.txt').read().split(); B=[W[i:i+60] for i in range(0,len(W),60)]
S='给每个词标注最常见的英文读音。每行输出：原词<TAB>读音。读音用 CMU 词典的 ARPAbet 音素（39 个，不带重音数字），空格分隔。如果这个词通常按字母逐个念（如 npc、dlc、ssr），读音写 LETTERS。如果是拼音或不是英文词、读不准，写 SKIP。例：zigbee	Z IH G B IY。逐行对应，不要漏，不要解释。'
def go(b):
    o={}
    for _ in range(3):
        r=subprocess.run(['claude','-p','--model','claude-sonnet-5-6','--safe-mode','--tools','','--no-session-persistence','--system-prompt',S,'--output-format','json'],input='\n'.join(b),capture_output=True,text=True,timeout=200)
        for l in json.loads(r.stdout)['result'].splitlines():
            p=l.strip().split('\t')
            if len(p)==2 and p[0] in b and (p[1] in('LETTERS','SKIP') or all(x in PH for x in p[1].split())): o.setdefault(p[0],p[1])
        if len(o)>=len(b)-1: break
    return o
R={}
with ThreadPoolExecutor(9) as ex:
    for o in ex.map(go,B): R|=o
json.dump(R,open('oov.json','w'),ensure_ascii=False,indent=0); import collections
print(len(W),len(R),collections.Counter(v if v in('LETTERS','SKIP') else 'ph' for v in R.values()),list(R.items())[:25],[k for k,v in R.items() if v=='SKIP'][:20])
