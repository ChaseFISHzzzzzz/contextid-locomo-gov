"""Compare independent three-category answerability judgments by item ID."""
import json,sys
from collections import Counter
a,b=[json.load(open(p)) for p in sys.argv[1:]]
if a['version']!=b['version'] or {a['form'],b['form']}!={'A','B'}:
    raise ValueError('need A and B from the same edition')
def read(x):
    d={i:v['answer'] for i,v in x['answers'].items()}
    if x['completed']!=100 or set(d)!={f'{j:03}' for j in range(1,101)} or set(d.values())-{0,1,'?'}:
        raise ValueError('expected 100 three-category answers')
    return d
x,y=map(read,(a,b))
po=sum(x[i]==y[i] for i in x)/100
pe=sum(Counter(x.values())[k]*Counter(y.values())[k] for k in (0,1,'?'))/10000
print(dict(agreement=po,kappa=(po-pe)/(1-pe) if pe<1 else None,disagreements=[i for i in x if x[i]!=y[i]]))
