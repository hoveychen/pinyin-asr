"""run2.py MODEL COND[,COND]: 用真实识别结果测 LLM。COND 对应 trial/COND.json {trial_id: 拼音串}; 指令带设备清单"""
import json,sys,os,random
from concurrent.futures import ThreadPoolExecutor
from run import prompt,call
T=json.load(open('trial/t1.json')); os.makedirs('out2',exist_ok=True); m=sys.argv[1]; tot=[0,0]
def job(a):
    c,st,k,ids,H=a; fn=f'out2/smoke_{m}__{c}__{st}{k}.json'; res={}
    if os.path.exists(fn): return
    al={f'q{i}':t for i,t in enumerate(ids)}; u='\n'.join(f"id={q}\n  {H[t] or '（无声）'}" for q,t in al.items()); err=''
    for _ in range(3):
        try: txt,cost=call(m,prompt(st,('plain',.1,0),2 if st=='cmd' else 0),u); tot[0]+=cost
        except Exception as e: err=repr(e)[:200]; continue
        for l in txt.splitlines():
            try: j=json.loads(l.strip().rstrip(',')); res.setdefault(al[j['id']],j)
            except Exception: pass
        if len(res)==len(ids): break
    if len(res)<len(ids): print('MISSING',fn,len(ids)-len(res),err); tot[1]+=len(ids)-len(res)
    if len(res)==len(ids): json.dump(res,open(fn,'w'),ensure_ascii=False)
jobs=[]
for c in sys.argv[2].split(','):
    H=json.load(open(f'trial/{c}.json'))
    jobs+=[(c,st,k,ids,H) for st in T for k,ids in enumerate(T[st])]
with ThreadPoolExecutor(int(os.environ.get('W','8'))) as ex: list(ex.map(job,jobs))
print(m,sys.argv[2],'批',len(jobs),'费用 %.2f'%tot[0],'缺',tot[1])
