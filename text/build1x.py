import re,json
norm=lambda t:re.sub(r'\s+',' ',re.sub(r"[^A-Za-z\u4e00-\u9fff' ]",' ',re.sub(r'([A-Za-z])([\u4e00-\u9fff])',r'\1 \2',re.sub(r'([\u4e00-\u9fff])([A-Za-z])',r'\1 \2',t)))).strip()
key=lambda t:re.sub(r'[^a-z\u4e00-\u9fff]','',t.lower())
TE=[l.split('\t')[1] for l in open('../llm/cmds.tsv')]; NW=[l.split('\t')[0] for l in open('../llm/en/new.tsv')]
BAN={key(t) for t in TE+NW if len(key(t))>=3}|{key(x['hz']) for x in json.load(open('../llm/items.json')) if x['set']=='woz'}
