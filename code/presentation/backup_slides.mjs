/** Compact Q&A appendix. The main talk ends at its original thank-you slide. */
import fs from 'node:fs/promises';
import path from 'node:path';
const SKILL=process.env.PRESENTATION_SKILL_DIR||'/home/ss3813/.codex/plugins/cache/openai-primary-runtime/presentations/26.1201.11735/skills/presentations';
const {defineLayoutSlot,fillLayoutSlot,addSlideNumber}=await import(path.join(SKILL,'container_tools/native_layout_slots.mjs'));
const {makeSpeakerNotesParagraphs}=await import(path.join(SKILL,'container_tools/artifact_tool_utils.mjs'));
export async function appendBackupSlides(p,{ROOT}){
 if(p.slides.items.length!==19)throw Error('Appendix requires the 19-slide main talk');
 const FONT='Roboto',O='#F76902',K='#161616',G='#555555',W='#FFFFFF',L='#E5E5E5';
 const snapshot=JSON.parse(await fs.readFile(path.join(ROOT,'resources/reports/final_held_out_test_metrics.json'),'utf8'));
 const master=p.masters.add('RIT Q&A backup master');
 const rect=(s,x,y,w,h,fill='none',geometry='rect')=>s.shapes.add({geometry,position:{left:x,top:y,width:w,height:h},fill,line:{style:'solid',fill:'none',width:0}});
 function text(s,value,x,y,w,h,size=17,color=K,bold=false,name){const a=s.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});a.text=value;a.text.style={fontFamily:FONT,fontSize:`${size}pt`,color,bold,verticalAlignment:'middle',wrap:true};return a;}
 rect(master,0,0,1280,10,O);rect(master,60,666,1160,1,L);
 text(master,'CISC 635: Introduction to Machine Learning',60,675,1050,20,10,G);
 addSlideNumber(master,{position:{left:1170,top:675,width:50,height:20},style:{fontFamily:FONT,fontSize:'10pt',color:G}});
 const layout=p.layouts.add('RIT Q&A backup body');layout.setParentLayoutId(master.id);
 const title=defineLayoutSlot(layout,{name:'Title',type:'title',index:0,position:{left:58,top:83,width:1160,height:66},style:{fontFamily:FONT,fontSize:'32pt',color:K,bold:true}});
 const kicker=defineLayoutSlot(layout,{name:'Section label',type:'body',index:1,position:{left:60,top:37,width:1120,height:25},style:{fontFamily:FONT,fontSize:'12.5pt',color:O,bold:true}});
 const subtitle=defineLayoutSlot(layout,{name:'Subtitle',type:'subtitle',index:2,position:{left:60,top:153,width:1150,height:45},style:{fontFamily:FONT,fontSize:'17pt',color:G}});
 let index=0;
 function base(name,lead=''){if(/[.]$/.test(name)||/[.]$/.test(lead))throw Error('Heading ends with a period');const s=p.slides.add({layoutId:layout.id});s.background.fill=W;s.hidden=true;fillLayoutSlot(s,title,name);fillLayoutSlot(s,kicker,`BACKUP B${++index}`);if(lead)fillLayoutSlot(s,subtitle,lead);return s;}
 function arrow(s,x,y,w=35,left=false){rect(s,x,y,w,20,'#A2AAAD',left?'leftArrow':'rightArrow');}
 function node(s,x,y,w,h,heading,body,bodySize=16){rect(s,x,y,w,h,'#F4F4F4');text(s,heading,x+13,y+9,w-26,36,18,K,true,'Panel heading');text(s,body,x+13,y+46,w-26,h-49,bodySize,G);}
 function notes(s,cues,sources){s.speakerNotes.text=makeSpeakerNotesParagraphs({cues,sources});}
 function table(s,values,x,y,w,h,widths,size=17){let t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,columnWidths:widths,values});t.borders.assign({style:'solid',fill:L,width:1});for(let r=0;r<values.length;r++){t.rows[r].height=h/values.length;for(let c=0;c<values[0].length;c++){let cell=t.getCell(r,c);cell.fill=r===0?K:W;cell.text.style={fontFamily:FONT,fontSize:`${size}pt`,color:r===0?W:K,bold:r===0||c===0};}}return t;}
 async function image(s,file,x,y,w,h){const bytes=await fs.readFile(path.join(ROOT,'resources/presentation/figures/backup',file));s.images.add({blob:bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),contentType:'image/png',alt:file,fit:'contain',position:{left:x,top:y,width:w,height:h}});}

 let s=base('Model architectures','Simplified structures of the pretrained models we fine-tuned');
 const models=[
  ['RF-DETR Medium',[['DINOv2 ViT','Image patches and\nvisual features'],['Projector','Multi-scale\nfeature maps'],['DETR decoder','Object queries\nand attention'],['Box/class heads','One-to-one\ndetections']]],
  ['YOLO26 Medium',[['CNN backbone','C3k2, SPPF\nand C2PSA'],['Feature fusion','P3, P4, P5\nfeature maps'],['Dual heads','One-to-many +\none-to-one'],['Postprocessing','Primary: NMS\nAlternate: NMS-free']]],
  ['Original YOLOv5 Medium',[['CNN backbone','Conv, C3\nand SPPF'],['Feature fusion','Top-down and\nbottom-up fusion'],['Anchor heads','Boxes, objectness\nand class scores'],['NMS','Remove overlapping\nbox predictions']]]
 ];
 models.forEach(([name,blocks],r)=>{let y=205+r*145;text(s,name,75,y,1130,34,18,K,true,'Panel heading');blocks.forEach(([heading,body],i)=>{let x=75+i*295;node(s,x,y+35,245,100,heading,body);if(i<3)arrow(s,x+254,y+76,31);});});
 notes(s,['RF-DETR predicts a set of objects through learned queries. YOLO makes dense multi-scale predictions. These are schematic summaries, not layer-by-layer network plots.','The YOLO26 primary accuracy head uses NMS; its alternate one-to-one head is evaluated separately. We did not run architecture search ourselves.'],['RF-DETR 1.10.1: https://github.com/roboflow/rf-detr/tree/1.10.1 and https://arxiv.org/abs/2511.09554','YOLO26: https://docs.ultralytics.com/models/yolo26/; installed pinned 8.4.164 cfg/models/26/yolo26.yaml','Original YOLOv5 commit 402e17ddf820996f51a191cbb798376e1144f069, models/yolov5m.yaml and models/yolo.py']);

 s=base('Training hyperparameters','Fixed project settings combined with each model’s native training recipe');
 table(s,[['Setting','RF-DETR','YOLO26','YOLOv5'],['Initialization','COCO pretrained','COCO pretrained','COCO pretrained'],['Input size','576 px','640 px','640 px'],['Loader batch','8 × 2 accumulation','16 images','16 images'],['Optimizer','AdamW (default)','MuSGD (auto)','SGD'],['Base learning rate','0.0001','0.01 (auto)','0.01'],['Epochs run / limit','50 / 50','140 / 200','177 / 200'],['Stopping patience','Disabled','30','30'],['Train sampling','Class-aware, cap 1.5','Natural','Natural'],['Random seed','42','42','42']],75,210,1120,400,[280,280,280,280],15);
 text(s,'YOLO uses native accumulation toward nominal batch 64 after warm-up. We did not run a hyperparameter search.',75,618,1110,39,12.5,G);
 notes(s,['We explicitly set RF-DETR learning rate and selected batch 8 with two accumulation steps. AdamW is the pinned library default, without an optimizer override.','YOLO26 requested optimizer=auto. Its actual training log resolves MuSGD with learning rate 0.01 and momentum 0.9. The saved requested momentum 0.937 is not the resolved value.','YOLOv5 uses SGD, base LR 0.01 and momentum 0.937. Both YOLO recipes configure weight decay 0.0005, warm-up 3 epochs, mosaic 1.0, horizontal flip 0.5 and mixup 0. Native accumulation targets nominal batch 64, varying during warm-up.','RF-DETR sampling uses inverse square-root class frequency capped at 1.5. This is a recipe comparison, not a controlled architecture ablation.'],['resources/presentation/evidence/backup_training_settings.json records selected native settings and source hashes','resources/reports/experiments/{rfdetr,yolo26,yolov5}/config.json','Pinned RF-DETR 1.10.1 TrainConfig and training implementation; YOLOv5 pinned train.py lines 235–236; Ultralytics 8.4.164 engine/trainer.py accumulation rule']);

 s=base('Metrics across training epochs','Native validation curves from the completed runs');
 await image(s,'epoch_metrics.png',55,197,1170,342);
 table(s,[['Completed / limit','RF-DETR','YOLO26','YOLOv5'],['Epochs','50 / 50','140 / 200','177 / 200']],75,550,1120,82,[280,280,280,280],17);
 text(s,'RF-DETR uses EMA curves. Native metrics differ from the common final evaluator.',75,639,1120,22,11,G);
 notes(s,['RF-DETR ran its fixed 50-epoch budget. YOLO26 and YOLOv5 stopped with native patience 30.','The plot shows AP50 and mAP50–95 as reported by each training library. It illustrates learning progress, not the common evaluator’s final score. RF-DETR uses its saved EMA validation series.','Native curve maxima occur at epochs 35/110/147 for the plotted RF-DETR EMA/YOLO26/YOLOv5 mAP columns. These maxima do not assert an RF-DETR saved-checkpoint epoch.'],['resources/reports/experiments/rfdetr/reports/training_history.csv: epoch, val/ema_mAP_50, val/ema_mAP_50_95','resources/reports/experiments/yolo26/reports/training_history.csv: metrics/mAP50(B), metrics/mAP50-95(B)','resources/reports/experiments/yolov5/reports/training_history.csv: metrics/mAP_0.5, metrics/mAP_0.5:0.95']);

 for(const [key,titleText] of [['yolo26','YOLO26 test confusion matrix'],['yolov5','YOLOv5 test confusion matrix']]){
  const m=snapshot.models[key];s=base(titleText,`${key==='yolo26'?'Primary accuracy head':'Original YOLOv5'} at confidence ${m.confidence_threshold.toFixed(2)}, IoU 0.50`);
  await image(s,`${key}_confusion.png`,40,200,820,445);
  text(s,String(m.unmatched_ground_truth),910,222,280,57,32,O,true);text(s,'objects without\na matching detection',910,282,290,76,18);
  text(s,String(m.class_confusions),910,397,280,50,28,K,true);text(s,'localized objects with\nthe wrong species label',910,453,290,76,17,G);
  text(s,`Micro F1: ${(100*m.operating.f1).toFixed(2)}%`,910,577,290,42,17,G);
  notes(s,['Rows are ground-truth classes and columns are predicted classes. The unmatched column counts missed localizations. The unmatched row counts spurious predictions.','Wrong-species localized matches contribute both a false positive and a false negative. The denominator is 1,380 test boxes. All figures use validation-selected frozen thresholds.'],[`resources/reports/final_held_out_test_metrics.json: models.${key}.confusion and operating`,`resources/reports/experiments/${key}/reports/test/metrics.json`]);
 }

 s=base('Data preparation workflow','A repeatable model-assisted annotation process');
 const top=[['1  Collect images','Source, observation,\nlicense and species'],['2  Define labels','Ten species plus\ngeneric squirrel'],['3  Propose boxes','Box model proposes\ninitial boxes'],['4  Review boxes','Most images and boxes\nreviewed in PyLabel']];
 top.forEach(([a,b],i)=>{let x=75+i*295;node(s,x,220,245,131,a,b,15);if(i<3)arrow(s,x+254,274,31);});
 rect(s,1078,366,22,37,'#A2AAAD','downArrow');
 const lower=[['8  Freeze export','COCO images + labels\nverify hashes and\nYOLO conversion'],['7  Group split','Approx. 70 / 15 / 15\nwith class coverage'],['6  Deduplicate','Remove exact copies\ngroup related scenes'],['5  Normalize','Check boxes and EXIF\nRGB, long side\n≤1152 px']];
 lower.forEach(([a,b],i)=>{let x=75+i*295;node(s,x,419,245,143,a,b,15);if(i<3)arrow(s,x+254,479,31,true);});
 text(s,'After review, freeze the accepted labels and source identity before training.',75,603,1120,44,17,G);
 notes(s,['The assisting bounding-box model proposed annotations. Most images received sufficient model-assisted manual review in PyLabel, including checks and corrections to their boxes. This does not imply every image received exhaustive review.','This diagram is a refined workflow for preparing similar data. It omits discarded drafts and failed attempts while preserving the safeguards used in the final export.','Transform boxes with EXIF orientation and resizing. Never infer species solely from a model proposal. Keep original labels, provenance and review decisions traceable.','The final exporter requires matching source annotation/image fingerprints, QA passed and no unresolved cases. It writes a new immutable version. YOLO conversion preserves images/splits and maps category IDs 1–11 to 0–10.'],['User clarification: most images received sufficient semi-autonomous manual review','code/scripts/export_squirrel_v2_audited_coco.py: prepare_entries, dedupe_exact, risk_components, assign_splits, export_dataset','code/src/csci_635_ml_project/baseline_data.py: immutable COCO-to-YOLO export and identity checks']);

 s=base('Dataset distributions','8,554 images and 9,109 boxes across the audited train, validation and test splits');
 await image(s,'data_distributions.png',55,204,1170,398);
 text(s,'93.9% of images contain one box. Median box area is 9.0% of its image area.',75,621,1120,34,15,G);
 notes(s,['The class plot counts images by their source species label, not bounding-box counts. All three splits are included.','Image width/height uses exported annotation dimensions. Box area is normalized by the area of its own image. These relative sizes differ from COCO’s fixed pixel-area categories.','The export keeps images as RGB, corrects EXIF orientation, resizes the long side to at most 1,152 pixels and does not upscale. A one-box image need not contain exactly one biological animal if annotation is incomplete.'],['resources/presentation/evidence/backup_data_stats.json, derived from verified COCO annotation hashes','data/dataset_manifest.json: species_distribution, split_counts, annotation_counts and preprocessing','code/presentation/prepare_backup_evidence.py and create_backup_figures.py']);

 s=base('Split quality and leakage checks','Keep duplicates and related images from crossing split boundaries');
 node(s,75,219,340,123,'Exact-duplicate check','Hash decoded pixels\nremove exact duplicate images');arrow(s,426,270,35);
 node(s,470,219,340,123,'Related-image grouping','pHash ≤4, observations\nand reviewed scenes');arrow(s,821,270,35);
 node(s,865,219,340,123,'Group-level split','One split per risk group\nrebalance by class');
 text(s,'Export gate: valid boxes, consistent classes, passing review and no split overlap',75,372,1120,54,20,K,true,'Panel heading');
 node(s,75,458,340,123,'Training: 5,988 images','Learn model parameters\nRF-DETR sampling only here');
 node(s,470,458,340,123,'Validation: 1,282 images','Select checkpoints\nand confidence thresholds');
 node(s,865,458,340,123,'Test: 1,284 images','Use the selected settings\nfor the final comparison');
 text(s,'Freeze manifest and annotation/image identities. Stop when inputs no longer match.',75,612,1120,39,15,G);
 notes(s,['pHash means perceptual hashing. Similar hashes identify risk relationships; they do not prove identical pixels or decide a species label. Tight pHash relationships and reviewed related-scene edges are linked with observation groups using connected components.','The exporter preserves a single split per risk component, conservatively keeps large or cross-split components in training, and rebalances eligible small groups toward 15% validation and test per class.','Checks apply to all splits before model training. Training sampling does not rebalance validation/test. Checkpoint and operating threshold selection use validation, then remain fixed for the test comparison.','These controls reduce known duplication and related-scene leakage. They do not prove independence from every photographer, scene or pretraining source.'],['code/scripts/export_squirrel_v2_audited_coco.py: PHASH_GROUP_DISTANCE=4, risk_components, assign_splits, write_export','data/dataset_manifest.json: risk_grouping and source fingerprints','code/src/csci_635_ml_project/baseline_data.py: stale annotations, image hashes and category/split guards']);
 return {mainSlides:19,backupSlides:index,totalSlides:19+index,hiddenBackups:true};
}
