"""Reddit-v2, gate 3: why it fails. Upper limits only, aggregates only; run after the gates and changes none of them. Train: 1 sample in 12."""
import importlib.util,json,re,collections
from pathlib import Path
R=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('F',R/'reddit_v2_feasibility.py');F=importlib.util.module_from_spec(sp);sp.loader.exec_module(F)
G=F.G3;import pandas as pd
ml=pd.read_csv(R/'external_validation/movielens_32m/movies.csv');ix=G.Index()
for i,t in zip(ml.movieId,ml.title): ix.add(int(i),*G.movielens_titles(t))
uniq=lambda n:sum(len(v) for v in ix.main.get(n,{}).values())==1
e2i=json.loads((R/'data/dataset/redial/nltk/entity2id.json').read_text(encoding='utf-8'))
names={k[29:-1] for k in e2i if k.startswith('<http://dbpedia.org/resource/')}
gre=re.compile(r'\b(?:'+'|'.join(v for k,v in F.GENRE_WORDS.items() if k in names)+r')\b',re.I)
db=F.DBpedia(names,[],ix)
for s,step in (('train',12),('validation',1),('test',1)):
    c=collections.Counter();L=[]
    for j,(p,seen,gt) in enumerate(F.read(s)):
        if j%step: continue
        v=p[-1]['content'].split(F.PREFIX,1)[1];low=v.lower();K=[G.normalise(t) for t in seen]
        o=bool(gre.search(v)) or db.has_name(v)
        y=any(F.title_year(v,low,t) for t in seen)
        c['n']+=1;c['E2orE3']+=o;c['anyseen']+=bool(seen);c['year after a title']+=y
        c['committed rule, every dated title linked']+=y or o
        c['unique titles all linked, or E2/E3']+=any(map(uniq,K)) or y or o
        c['every dialogue title linked, or E2/E3']+=bool(seen) or o
        L.append(len(v.split()))
    print(s,{k:(round(x/c['n'],4) if k!='n' else x) for k,x in c.items()},'words median/p90/p99',[int(pd.Series(L).quantile(q)) for q in(.5,.9,.99)],flush=True)
