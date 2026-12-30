"""Tipos de falso positivo da detecção por faixa de PPM (parcial, duplicata, classe errada, fundo)."""
import json,numpy as np,pandas as pd,sys

import pycocotools.mask as mu
from src.camera import geometry,PPM_BINS,PPM_LABELS
G=json.load(open('data/labels_coco/annotations_detection_coco.json'));N={i['id']:i['file_name'] for i in G['images']}
R=[]
for s in(500,1333,2560):
  P=[p for p in json.load(open(f'outputs/predictions/predictions_det_{s}.json')) if p['score']>=.5 and p['category_id'] in(1,3,4)]
  for i,n in N.items():
    g=[a for a in G['annotations'] if a['image_id']==i and a['category_id'] in(1,3,4)];used=set()
    for p in sorted([p for p in P if p['image_id']==i],key=lambda p:-p['score']):
      same=[(mu.iou([p['bbox']],[a['bbox']],[0])[0,0],a) for a in g if a['category_id']==p['category_id']]
      free=[x for x in same if x[1]['id'] not in used]
      b=max(free,key=lambda x:x[0],default=(0,None))
      if b[0]>=.5: used.add(b[1]['id']);continue
      m=max([x[0] for x in same],default=0)
      ins=max([mu.iou([p['bbox']],[a['bbox']],[1])[0,0] for _,a in same],default=0)
      o=max([mu.iou([p['bbox']],[a['bbox']],[0])[0,0] for a in g if a['category_id']!=p['category_id']],default=0)
      k='duplicate' if m>=.5 else 'wrong class' if o>=.5 else 'partial/loose' if m>=.1 or ins>.6 else 'background'
      R.append((s,n,p['category_id'],round(geometry(n)['ppm']),k,round(p['score'],2),[round(v) for v in p['bbox']]))
R=pd.DataFrame(R,columns='s n c ppm k score b'.split());R['hi']=pd.cut(R.ppm,[0,100,300,5000],labels=['<100','100-300','>300'])
print(R.pivot_table(index=['s','hi'],columns='k',values='n',aggfunc='count',observed=False).fillna(0).astype(int))
print(pd.crosstab([R.s,R.k],R.c))
print(R[(R.k=='background')&(R.s==1333)].to_string())
