"""Render Q&A figures from tracked epoch histories and frozen annotation statistics."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
PRESENTATION=ROOT/'resources/presentation'
OUT=PRESENTATION/'figures/backup';OUT.mkdir(parents=True,exist_ok=True)
for font in (PRESENTATION/'fonts').glob('*.ttf'):font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':'Roboto','font.size':15,'axes.spines.top':False,
                     'axes.spines.right':False,'savefig.facecolor':'white'})
ORANGE='#F76902';GRAY='#555555';BLUE='#009CBD'
experiments=ROOT/'resources/reports/experiments'
summary={}
fig,axes=plt.subplots(1,3,figsize=(14,4.6),layout='constrained',sharey=True)
for ax,(key,title,ap50,mapcol) in zip(axes,[
 ('rfdetr','RF-DETR (EMA)','val/ema_mAP_50','val/ema_mAP_50_95'),
 ('yolo26','YOLO26','metrics/mAP50(B)','metrics/mAP50-95(B)'),
 ('yolov5','YOLOv5','metrics/mAP_0.5','metrics/mAP_0.5:0.95')]):
 rows=list(csv.DictReader((experiments/key/'reports/training_history.csv').open()))
 epochs=[int(row['epoch']) for row in rows]
 for column,label,color,style in [(ap50,'AP50',GRAY,'--'),(mapcol,'mAP50–95',ORANGE,'-')]:
  ax.plot(epochs,[100*float(row[column]) for row in rows],label=label,color=color,ls=style,lw=2.7)
 ax.set(title=title,xlabel='Epoch',ylim=(0,100),xlim=(1,epochs[-1]));ax.grid(alpha=.15)
 summary[key]={'completed_epochs':epochs[-1],'epoch_column':'epoch','map_column':mapcol,
               'ap50_column':ap50,'native_map_max_epoch':int(max(rows,key=lambda r:float(r[mapcol]))['epoch'])}
axes[0].set_ylabel('Native validation metric (%)')
axes[1].legend(loc='lower right',frameon=False,fontsize=13)
fig.savefig(OUT/'epoch_metrics.png',dpi=180);plt.close(fig)
(PRESENTATION/'evidence/backup_epoch_summary.json').write_text(json.dumps(summary,indent=2)+'\n')

snapshot=json.loads((ROOT/'resources/reports/final_held_out_test_metrics.json').read_text())
labels=['C. erythraeus','S. aureogaster','S. carolinensis','S. granatensis','S. griseus','S. lis',
        'S. niger','S. vulgaris','T. douglasii','T. hudsonicus','Generic','Unmatched']
for key in ('yolo26','yolov5'):
 counts=np.asarray(snapshot['models'][key]['confusion'])
 fig,ax=plt.subplots(figsize=(9,7.5),layout='constrained')
 ax.imshow(counts,cmap='Oranges',vmin=0,vmax=110)
 ax.set_xticks(range(12),labels,rotation=48,ha='right',fontsize=12)
 ax.set_yticks(range(12),labels,fontsize=12)
 ax.set_xlabel('Predicted label',fontsize=15);ax.set_ylabel('Ground-truth label',fontsize=15)
 for i in range(12):
  for j in range(12):
   value=int(counts[i,j])
   if value:ax.text(j,i,str(value),ha='center',va='center',fontsize=11,color='white' if value>68 else '#222222')
 fig.savefig(OUT/f'{key}_confusion.png',dpi=180);plt.close(fig)

stats=json.loads((PRESENTATION/'evidence/backup_data_stats.json').read_text())
fig=plt.figure(figsize=(14,6.1),layout='constrained')
grid=fig.add_gridspec(2,2,width_ratios=[1.3,1])
ax=fig.add_subplot(grid[:,0]);left=np.zeros(11)
for split,color,label in [('train',ORANGE,'Train'),('valid','#7C878E','Validation'),('test',BLUE,'Test')]:
 vals=np.array([stats['class_image_counts'][split][name] for name in stats['categories']])
 ax.barh(range(11),vals,left=left,color=color,label=label,height=.68);left+=vals
for i,total in enumerate(left):ax.text(total+10,i,str(int(total)),va='center',fontsize=12)
ax.set_yticks(range(11),labels[:-1],fontsize=13);ax.invert_yaxis();ax.set_xlabel('Images')
ax.set_xlim(0,1130);ax.set_title('Images by class',loc='left',fontweight='bold');ax.legend(frameon=False,ncol=3,loc='upper right',fontsize=12,bbox_to_anchor=(1,1.07))
for r,(field,title,xlabel,denominator) in enumerate([
 ('image_aspect_ratio','Image shapes','Width / height',stats['image_count']),
 ('box_area_fraction','Bounding-box sizes','Box area / image area',stats['box_count'])]):
 ax=fig.add_subplot(grid[r,1]);data=stats[field];edges=np.array(data['edges']);counts=np.array(data['counts']);percent=100*counts/denominator
 if field=='image_aspect_ratio':
  names=['<0.5','0.5–.75','.75–1','1–1.25','1.25–1.5','1.5–2','2–3','≥3']
  ax.bar(range(len(counts)),percent,color='#7C878E');ax.set_xticks(range(len(counts)),names,rotation=22,fontsize=10)
 else:
  ax.bar((edges[:-1]+edges[1:])/2,percent,width=.085,color=ORANGE);ax.set_xlim(0,1);ax.set_xticks([0,.25,.5,.75,1])
 ax.set_ylabel('%',rotation=0,labelpad=12);ax.set_xlabel(xlabel,fontsize=13);ax.set_title(title,loc='left',fontweight='bold',fontsize=15);ax.grid(axis='y',alpha=.12)
fig.savefig(OUT/'data_distributions.png',dpi=180);plt.close(fig)
print('Rendered epoch curves, two confusion matrices, and data distributions.')
