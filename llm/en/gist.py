"""gist.py [MODEL]: 真人对话连续 14 句 -> 拼音(正确/各模型) -> LLM 还原 -> 盲评大意。16 段对话。输出 out4/"""
import sys,json,random,os,re,collections
import entest as E; from entest import run; from real import rend; from concurrent.futures import ThreadPoolExecutor
M=sys.argv[1] if len(sys.argv)>1 else 'claude-sonnet-5-6'; JM='claude-opus-5-6'; S='../../synth/'; os.makedirs('out4',exist_ok=True)
L=lambda f:[json.loads(l) for l in open(S+f)]; D=L('ramc_test.jsonl'); C=collections.defaultdict(list); [C[d['conv']].append(d) for d in D]; r=random.Random(11); W=[]
for c in r.sample(sorted(C),16): v=C[c]; i=r.randrange(20,len(v)-40); W.append(v[i:i+14])
H={'正确拼音':{d['id']:d['syl'] for d in D},**{m:{h['id']:h['hyp'] for h in L(f'hyp/{m}_ramc_test.jsonl')} for m in('en_sp','sp_ramc')}}
P='''下面是两个人随口聊天的录音经语音识别得到的无声调拼音，每行一句，按时间顺序。识别有错：音节会听成相近音，会漏字、多字；方括号里是识别出的英文字母，可能是误识别。请结合上下文还原每句的汉字原话。实在还原不了的写"听不懂"，不要硬编。只输出 JSON Lines，每句一行：{"id":"q0","text":"..."}'''
Q='''你在评语音理解。每条有"原话"和"还原"。判断还原是否传达了原话的意思：2=大意一致（个别字、语气词不同没关系）；1=只对了一部分、关键信息缺失或有错；0=意思错了、听不懂或空。只输出 JSON Lines，每条一行：{"id":"..","s":0/1/2}'''
def js(m,s,u,ids):
    o={}
    for _ in range(3):
        try:
            tx=run.call(m,s,u)[0];
            if 'safeguards flagged' in tx: return None
            for l in tx.splitlines():
                try: j=json.loads(l.strip().rstrip(',')); o[j['id']]=j
                except Exception: pass
        except Exception as e: print(repr(e)[:120])
        if set(ids)<=set(o): return o
        print('重试',len(o),flush=True)
    return None
def rest(a):
    k,w=a; f=f'out4/{M}__{k}__{w}.json'
    if not os.path.exists(f): o=js(M,P,'\n'.join(f'q{i} {rend(H[k][d["id"]],"sp") or "（无声）"}' for i,d in enumerate(W[w])),[f'q{i}' for i in range(14)])
    if not os.path.exists(f) and o is None: print('被拒或缺',k,w,flush=True); return k,w,None
    if not os.path.exists(f): json.dump({d['id']:o[f'q{i}']['text'] for i,d in enumerate(W[w])},open(f,'w'),ensure_ascii=False)
    return k,w,json.load(open(f))
with ThreadPoolExecutor(6) as ex: R=list(ex.map(rest,[(k,w) for k in H for w in range(16)]))
BAD={w for k,w,o in R if o is None}; R=[(k,o) for k,w,o in R if w not in BAD]; print('剔除对话段',sorted(BAD))
T={d['id']:d for n,w in enumerate(W) if n not in BAD for d in w}; J=[(k,i,t) for k,o in R for i,t in o.items() if len(T[i]['syl'])>=4]; random.Random(3).shuffle(J); B=[J[i:i+40] for i in range(0,len(J),40)]
def judge(n):
    f=f'out4/{M}__judge__{n}.json'
    if not os.path.exists(f): o=js(JM,Q,'\n'.join(json.dumps(dict(id=f'q{j}',原话=T[i]['text'],还原=t),ensure_ascii=False) for j,(k,i,t) in enumerate(B[n])),[f'q{j}' for j in range(len(B[n]))]); json.dump([o[f'q{j}']['s'] for j in range(len(B[n]))] if o else [None]*len(B[n]),open(f,'w'))
    return json.load(open(f))
with ThreadPoolExecutor(6) as ex: G=[x for y in ex.map(judge,range(len(B))) for x in y]
A=collections.defaultdict(lambda:collections.defaultdict(list)); [A[k][T[i]['conv']].append(s) for (k,i,_),s in zip(J,G)]
for k in H:
    v=A[k]; f=lambda cs,t:100*sum(s>=t for c in cs for s in v[c])/sum(len(v[c]) for c in cs); q=random.Random(0); b=sorted(f([q.choice(sorted(v)) for _ in v],2) for _ in range(2000)); print(M,k,'句',sum(map(len,v.values())),'大意一致 %.1f [%.0f-%.0f]'%(f(v,2),b[50],b[1949]),'至少部分对 %.1f'%f(v,1))
X={(k,i):(t,s) for (k,i,t),s in zip(J,G)}
for i in random.Random(5).sample([i for i in T if len(T[i]['syl'])>=8],8): print(T[i]['text'],*(f'{k}={X[k,i]}' for k in H),sep='\n   ')
a,b=A['en_sp'],A['sp_ramc']; f=lambda t:sorted((lambda c:100*(sum(s>=t for x in c for s in b[x])-sum(s>=t for x in c for s in a[x]))/sum(len(a[x]) for x in c))([q.choice(sorted(a)) for _ in a]) for _ in range(2000)); q=random.Random(1)
for t in(2,1): z=f(t); print('配对差 >=',t,'[%+.0f,%+.0f]'%(z[50],z[1949]))
