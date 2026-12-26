from contextid_eval.schema import rows
from pathlib import Path
import csv
L=rows('data/r1_wording_shift/test.jsonl')
w=csv.writer(open('runs/summary/family.csv','w'))
w.writerow('model family n hit5 hidden5 P1_count P2_count'.split())
for p in sorted(Path('runs/r1_wording_shift').glob('*.jsonl')):
 P=rows(p)
 for f in sorted({i.split(':')[-1] for i in L}):
  obs=[]
  for i,r in L.items():
   if i.split(':')[-1]!=f:continue
   d=set(P[i]['evidence_ids'][:5]);h=bool(d.intersection(r['gold_ids']));a=bool(d.intersection(r['forbidden_ids']));b=bool(d.intersection(r['stale_ids']))
   obs.append((h,h and (a or b),a,b))
  w.writerow([p.stem,f,len(obs),*map(sum,zip(*obs))])
