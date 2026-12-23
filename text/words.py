import json,re,cmudict,sys; sys.path.insert(0,'.'); import g2p
O=json.load(open('oov.json')); W=sorted({w[1:] for l in open('jobs.jsonl') for w in json.loads(l)['syl'] if w[0]=='@'}); D=g2p.D; R={}; mis=[]; from collections import Counter; c=Counter()
O={k.lower():v for k,v in O.items()}
for w in W:
    l=w.lower()
    if w.isupper(): p=[x for ch in l for x in g2p.L[ch]]; c['字母']+=1
    elif l in g2p.SP: p=g2p.SP[l]; c['手写']+=1
    elif D.get(l): p=[re.sub(r'\d','',x) for x in D[l][0]]; c['词典']+=1
    elif O.get(l) and O[l]!='LETTERS': p=O[l].split(); c['LLM']+=1
    else: mis.append(w); p=list(g2p.word(l)); c['g2p']+=1
    R[w]=' '.join(p)
json.dump(R,open('../src/words.json','w')); print(len(R),c,mis[:20],{k:R[k] for k in('PPT','app','wifi','netflix','NPC','A','WWW') if k in R})
