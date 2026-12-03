/** Build the course presentation using @oai/artifact-tool.
 * ARTIFACT_TOOL_MODULE may point to an installed artifact_tool.mjs.
 * SKIA_FONT_ROOTS must include resources/presentation/fonts for rendering.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {appendBackupSlides} from './backup_slides.mjs';
const {Presentation,PresentationFile}=await import(process.env.ARTIFACT_TOOL_MODULE||'@oai/artifact-tool');
const ROOT=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'../..');
const BUILD=process.env.SQUIRREL_PRESENTATION_BUILD||path.join(ROOT,'.presentation-build');
const FIG=path.join(ROOT,'resources/presentation/figures');
const evidence=JSON.parse(await fs.readFile(path.join(ROOT,'resources/reports/final_held_out_test_metrics.json'),'utf8'));
const p=Presentation.create({slideSize:{width:1280,height:720}});
p.theme.defaultFont='Roboto';
const O='#F76902',INK='#161616',GRAY='#555555',LIGHT='#E5E5E5',WHITE='#FFFFFF',BLUE='#009CBD';
const FONT='Roboto';
function shape(s,x,y,w,h,fill='none',geometry='rect',lineFill='none',lineWidth=0){return s.shapes.add({geometry,position:{left:x,top:y,width:w,height:h},fill,line:{fill:lineFill,width:lineWidth,style:'solid'}})}
function text(s,t,x,y,w,h,size=28,color=INK,bold=false){const a=shape(s,x,y,w,h);a.text=t;a.text.style={fontFamily:FONT,fontSize:size,color,bold,verticalAlignment:'middle',wrap:true};return a;}
function base(section,title,lead=''){const s=p.slides.add();s.background.fill=WHITE;shape(s,0,0,1280,10,O);text(s,section.toUpperCase(),60,37,1120,25,17,O,true);text(s,title,58,83,1160,66,41,INK,true);if(lead)text(s,lead,60,153,1150,45,23,GRAY);shape(s,60,666,1160,1,LIGHT);text(s,'CISC 635 · Introduction to Machine Learning',60,675,1050,19,13,GRAY);text(s,String(p.slides.items.length),1170,675,50,20,13,GRAY);return s;}
function notes(s,t){s.speakerNotes.text=t;}
function bullets(s,items,{x=75,y=215,w=1100,gap=105,size=28}={}){for(let i=0;i<items.length;i++){shape(s,x,y+i*gap+22,7,7,O);text(s,items[i],x+25,y+i*gap,w-25,84,size);}}
async function image(s,file,x,y,w,h){const b=await fs.readFile(path.join(FIG,file));s.images.add({blob:b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),contentType:'image/png',alt:file,fit:'contain',position:{left:x,top:y,width:w,height:h}});}
function arrow(s,x,y,w=52){shape(s,x,y,w,22,'#A2AAAD','rightArrow');}
function table(s,values,x,y,w,h,widths,size=24){const tb=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,values,columnWidths:widths});tb.borders.assign({style:'solid',fill:LIGHT,width:1});for(let r=0;r<values.length;r++){tb.rows[r].height=h/values.length;for(let c=0;c<values[0].length;c++){const cell=tb.getCell(r,c);cell.fill=r===0?INK:WHITE;cell.text.style={fontFamily:FONT,fontSize:size,color:r===0?WHITE:INK,bold:r===0||c===0};}}return tb;}
function number(v){return (100*v).toFixed(2);}
const modelKeys=['rfdetr','yolo26','yolov5'];const names=['RF-DETR','YOLO26','YOLOv5'];

// 1. Title.
let s=p.slides.add();s.background.fill=INK;shape(s,0,0,18,720,O);
text(s,'Squirrel detection and\nspecies classification',72,75,1110,155,55,WHITE,true);
text(s,'Comparing RF-DETR Medium, YOLO26 Medium,\nand YOLOv5 Medium',75,258,1080,90,30,O);
text(s,'Sunil Shrestha (ss3813)\nMd Abu Bakar Siddique (ms7607)\nLorenzo Tantalo (ljt6687)',75,400,1090,132,26,WHITE);
text(s,'CISC 635: Introduction to Machine Learning',75,565,1090,36,24,WHITE);
text(s,'Rochester Institute of Technology · November 30, 2026',75,612,1090,30,20,'#D0D3D4');
notes(s,'We compare three pretrained detection models on a reviewed squirrel dataset. The project brings together supervised learning, data preparation, transfer learning, model selection, and evaluation. Date is the preparation date. Team identities were supplied by the user.');

// Introduction: 3 slides.
s=base('Introduction','Problem and motivation','A supervised learning task: predict a bounding box and a species label.');
bullets(s,['Wildlife image collections need consistent labels.','Drawing boxes and checking species takes time.','A detector could help organize images for later ecological analysis.'],{x:65,y:229,w:625,gap:110,size:28});
await image(s,'introduction_14.png',755,208,440,383);
text(s,'Box + species label: Sciurus carolinensis',750,593,470,35,20,INK,true);
text(s,'Photo: skitterbug · CC BY · iNaturalist 10232873',750,629,470,24,14,GRAY);
notes(s,'Motivation is assistance with image organization and annotation. Animal abundance or deployment reliability was not evaluated. The image is an annotated dataset example, not a new inference result. Photo attribution: skitterbug, CC BY as recorded in source_manifest.jsonl, https://www.inaturalist.org/observations/10232873. Box added and image resized.');

s=base('Introduction','Main challenges');
await image(s,'introduction_45.png',70,184,438,430);
text(s,'Photo: eebee · CC BY · iNaturalist 105468081',70,625,475,25,14,GRAY);
text(s,'Species can look similar',570,205,620,48,30,INK,true);text(s,'A correct box can still receive the wrong species label.',570,257,620,70,27,GRAY);
text(s,'Appearance varies across images',570,365,620,48,30,INK,true);text(s,'Pose, lighting and background change. Related images can also leak across splits.',570,417,620,90,27,GRAY);
notes(s,'This image illustrates a cluttered scene. It does not establish why any particular prediction failed. Photo: eebee, CC BY recorded in source_manifest.jsonl, https://www.inaturalist.org/observations/105468081. Source observation/perceptual groups motivate leakage controls. Similar species and image variation motivate evaluation at both localization and classification levels.');

s=base('Introduction','Research objective and contribution');
text(s,'Research question',75,207,1120,43,28,O,true);
text(s,'How do RF-DETR and the YOLO models compare on squirrel detection and species classification?',75,267,1080,100,34,INK,true);
text(s,'What we built',75,414,1120,42,28,O,true);
bullets(s,['A reviewed dataset with 10 species and a generic squirrel class.','A shared test evaluation with class-level and detection-error analysis.'],{x:75,y:469,w:1110,gap:78,size:27});
notes(s,'The contribution is the reviewed project dataset and empirical comparison. Existing model architectures were fine-tuned. We do not claim a new architecture or novelty over all prior squirrel datasets. The objective is descriptive comparison under the recorded training configurations.');

// Methods and experiments: 6 slides.
s=base('Methods','Dataset','8,554 images and 9,109 annotated squirrel boxes across 11 classes.');
table(s,[['Split','Images','Objects'],['Training','5,988','6,379'],['Validation','1,282','1,350'],['Test','1,284','1,380']],75,229,700,300,[290,205,205],27);
text(s,'8,451',850,240,310,65,46,O,true);text(s,'images from iNaturalist\ncollections',850,310,330,86,25,INK);
text(s,'103',850,429,300,52,38,INK,true);text(s,'from other source collections',850,487,335,70,24,GRAY);
text(s,'The test set contains 1,380 labeled objects.',75,585,1110,45,25,GRAY);
notes(s,'Source: resources/reports/final_held_out_test_report.md and audited COCO annotations. Source labels: inaturalist_bulk 8,302, inaturalist 149, harrybaines 87, meyer_trailcam 16. Counts are images unless labeled objects. The data is predominantly iNaturalist, not the published iNaturalist benchmark.');

s=base('Methods','Data preprocessing and class imbalance');
const steps=[['Propose boxes','Initial detector'],['Semi-manual review','Verify in PyLabel'],['Group and split','Keep related images together']];
steps.forEach((a,i)=>{const x=78+i*395;shape(s,x,215,330,6,O);text(s,a[0],x,245,325,52,28,INK,true);text(s,a[1],x,308,330,77,24,GRAY);if(i<2)arrow(s,x+338,280,40);});
text(s,'Most images and boxes received model-assisted manual review in PyLabel.',78,390,1120,38,23,GRAY);
text(s,'Class imbalance',78,444,1120,45,29,O,true);
text(s,'RF-DETR used moderate class-aware sampling.\nThe YOLO models used the natural training distribution.',78,488,1110,85,28);
text(s,'Validation and test kept their natural distributions.',78,600,1110,32,23,GRAY);
notes(s,'Most images received sufficient model-assisted manual review in PyLabel, including checks and corrections to their boxes; this does not mean every image received exhaustive review. ML connection: label quality, data leakage, and imbalanced learning. The exporter removes exact duplicates and reviewed bad annotations, keeps observation and pHash risk groups within one split, and writes orientation-corrected RGB images. RF-DETR sampler uses inverse square-root class image frequency, capped at maximum weight ratio 1.5. No ablation isolates the sampler effect. Source: README, export code, and draft methods.');

s=base('Methods','Models and transfer learning','We fine-tuned COCO-pretrained weights for the 11 squirrel classes.');
text(s,'RF-DETR Medium',75,220,1120,40,28,O,true);
const rf=[['Image',''],['Vision transformer','features'],['Detection decoder','boxes + labels']];
rf.forEach((a,i)=>{let x=75+i*395;shape(s,x,286,330,92,'#F4F4F4');text(s,a[0],x+15,298,300,40,25,INK,true);if(a[1])text(s,a[1],x+15,341,300,27,20,GRAY);if(i<2)arrow(s,x+340,321,40);});
text(s,'YOLO26 Medium and YOLOv5 Medium',75,422,1120,40,28,O,true);
const yo=[['Image',''],['Convolutional features','multi-scale'],['Detection heads','boxes + labels']];
yo.forEach((a,i)=>{let x=75+i*395;shape(s,x,487,330,92,'#F4F4F4');text(s,a[0],x+15,499,300,40,25,INK,true);if(a[1])text(s,a[1],x+15,542,300,27,20,GRAY);if(i<2)arrow(s,x+340,522,40);});
notes(s,'ML connection: transfer learning reuses pretrained visual features and fine-tunes weights using labeled squirrel images. Diagrams are simplified model-family summaries, not full layer specifications. RF-DETR uses a DINOv2 vision-transformer backbone and detection decoder: https://github.com/roboflow/rf-detr and https://arxiv.org/abs/2511.09554. YOLO26: https://docs.ultralytics.com/models/yolo26/. Original YOLOv5 source is pinned at 402e17ddf820996f51a191cbb798376e1144f069.');

s=base('Experiments','Training setup','Seed 42 for all runs. RF-DETR: batch 8 × 2 accumulation. YOLO: loader batch 16.');
table(s,[['Setting','RF-DETR','YOLO26','YOLOv5'],['Input size','576 px','640 px','640 px'],['Completed epochs','50','140','177'],['Epoch limit','50','200','200'],['Early-stop patience','Disabled','30','30'],['Training sampling','Class-aware','Natural','Natural']],75,219,1120,348,[340,260,260,260],24);
text(s,'Hardware: NVIDIA GeForce RTX 5060 Ti.\nThe models also differed in optimizer and augmentation settings.',75,587,1120,63,23,GRAY);
notes(s,'ML connection: mini-batch optimization, training budgets, and early stopping. RF-DETR trained for a fixed 50 epochs. Both YOLO models used native early stopping and patience 30. RF-DETR batch 8 with accumulation 2. YOLO loader batch 16 with native accumulation targeting nominal batch 64 after warm-up. This compares model-specific recipes. Source: saved training configs/histories and final report. Model checkpoints were selected by validation criteria.');

s=base('Experiments','Model selection','Checkpoints and confidence thresholds were selected using validation data.');
await image(s,'validation_f1.png',60,209,800,405);
text(s,'Frozen thresholds',910,228,300,45,27,INK,true);
text(s,'RF-DETR    0.65\nYOLO26      0.62\nYOLOv5      0.61',910,305,300,137,27);
text(s,'We then evaluated\nthe selected models\non the test set.',910,477,300,116,25,GRAY);
notes(s,'ML connection: separate training, validation, and test roles to reduce selection bias. Threshold grid step 0.01 maximized validation micro F1 at IoU 0.50, ties choose the higher threshold. Native checkpoint criteria: RF-DETR/YOLO26 validation mAP50–95; YOLOv5 0.1 AP50 + 0.9 mAP50–95. YOLO26 plot is its primary accuracy head. Plot sources are tracked under resources/presentation/evidence. AP uses ranked predictions independently of these operating thresholds.');

s=base('Methods','Evaluation metrics');
shape(s,95,255,235,170,'none','rect',O,4);shape(s,185,309,235,170,'none','rect',BLUE,4);
text(s,'Ground truth',90,208,350,40,23,O,true);text(s,'Prediction',190,490,300,40,23,BLUE,true);
text(s,'IoU = overlap / union',85,559,420,45,26,INK,true);
text(s,'mAP50–95',540,207,660,42,28,INK,true);text(s,'Detection quality across classes and IoU thresholds from 0.50 to 0.95.',540,253,650,77,26,GRAY);
text(s,'Precision, recall and F1',540,370,660,42,28,INK,true);text(s,'At a fixed confidence threshold, a true positive needs a matching box and the correct species.',540,420,650,92,26,GRAY);
text(s,'We report micro scores at IoU 0.50.',540,548,650,52,24,O,true);
notes(s,'ML connection: precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2PR/(P+R). Micro metrics aggregate counts over classes. An overlapping prediction with the wrong species contributes both a false positive and a false negative. This diagram illustrates IoU conceptually. COCO AP averages ranked detections over IoU thresholds/classes and is independent of the frozen operating confidence. Source: common evaluator and final report.');

// Results: 4 slides.
s=base('Results','Detection performance','RF-DETR had the highest test mAP50–95 and micro F1.');
const maps=modelKeys.map(k=>Number(number(evidence.models[k].coco.mAP_50_95)));
s.charts.add('bar',{position:{left:65,top:205,width:750,height:275},categories:names,series:[{name:'Test mAP50–95',values:maps,fill:O,points:[{idx:0,fill:O},{idx:1,fill:'#7C878E'},{idx:2,fill:'#A2AAAD'}]}],barOptions:{direction:'column',grouping:'clustered',gapWidth:100},hasLegend:false,titlePlacement:'none',xAxis:{textStyle:{typeface:FONT,fontSize:21},line:{fill:'#BBBBBB',width:1}},yAxis:{min:0,max:80,majorUnit:20,numberFormatCode:'0',textStyle:{typeface:FONT,fontSize:18},title:{text:'mAP50–95 (%)',textStyle:{typeface:FONT,fontSize:18}},majorGridlines:{fill:'#E5E5E5',width:1}},dataLabels:{showValue:true,numberFormatCode:'0.00',position:'outEnd',textStyle:{typeface:FONT,fontSize:23,bold:true}},chartFill:WHITE,plotAreaFill:WHITE});
text(s,'12.98',895,245,310,70,48,O,true);text(s,'percentage-point lead\nover YOLO26',895,321,310,84,26,INK);
table(s,[['Micro metric (%)',...names],...['precision','recall','f1'].map(k=>[k==='f1'?'F1':k[0].toUpperCase()+k.slice(1),...modelKeys.map(m=>number(evidence.models[m].operating[k]))])],75,491,1120,144,[340,260,260,260],21);
notes(s,'Source: resources/reports/final_held_out_test_metrics.json and final report. Primary heads only. RF-DETR mAP 66.1050%, YOLO26 53.1283%, YOLOv5 50.3944%. Differences are descriptive single-seed results. F1 and precision/recall use separately validation-selected thresholds. No statistically significant difference is claimed.');

s=base('Results','Validation and test comparison','The model ranking was consistent on both splits.');
table(s,[['Model','Valid mAP','Test mAP','Valid F1','Test F1'],['RF-DETR','67.11','66.11','77.83','76.81'],['YOLO26','52.84','53.13','72.31','72.49'],['YOLOv5','51.69','50.39','71.77','70.57']],75,244,1120,260,[320,200,200,200,200],26);
text(s,'All values are percentages. The largest mAP change was about 1.3 points.',75,533,1120,48,24,GRAY);
text(s,'These gaps describe one split. They do not rule out overfitting or dataset bias.',75,598,1120,48,24,INK);
notes(s,'ML connection: checking generalization beyond the data used for model selection. Source: final report validation-to-test table. Native training loss scales/AP implementations differ, so they are not compared across models. No repeated runs or external-source test is available. Values are rounded independently.');

s=base('Results','Error analysis','RF-DETR test predictions at confidence 0.65.');
await image(s,'rfdetr_confusion.png',40,200,820,445);
text(s,'286',911,223,280,61,43,O,true);text(s,'objects without\na matching detection',911,290,286,71,24);
text(s,'120',911,397,280,53,36,INK,true);text(s,'localized objects with\nthe wrong species label',911,454,286,76,23,GRAY);
text(s,'62 unmatched predictions',911,577,286,59,21,GRAY);
notes(s,'Source: tracked RF-DETR confusion matrix. Rows are ground truth, columns predictions. The unmatched column represents missed localization, unmatched row represents spurious predictions. The last cell is not a true-negative count. 974 TP + 120 wrong-class matches + 286 unmatched GT = 1,380 GT boxes. RF-DETR had fewer localization misses than YOLO26 (364) and YOLOv5 (394), but YOLO26 had fewer wrong-class localized matches (112).');

s=base('Results','Ground truth and predictions');
await image(s,'example_3.png',60,190,820,212);
text(s,'Correct detection',925,229,295,43,27,INK,true);text(s,'Sciurus griseus\nConfidence: 0.73',925,279,295,84,24,GRAY);
await image(s,'example_98.png',60,419,820,212);
text(s,'Missed object',925,448,295,43,27,INK,true);text(s,'Sciurus niger\nNo prediction ≥ 0.65',925,498,295,84,24,GRAY);
notes(s,'Selected held-out examples, not estimates of frequency or causes. Test image 3: photo by Alex, CC BY recorded in source_manifest.jsonl, https://www.inaturalist.org/observations/100292762, photo 167373121. Test image 98: sudomir, CC BY, https://www.inaturalist.org/observations/113632550, photo 191961548. Images resized and annotated. Box color orange = ground truth; blue = prediction. Scores and retained predictions come from archived RF-DETR output.');

// Conclusions: 3 slides.
s=base('Conclusions','What we found');
text(s,'RF-DETR was the strongest model in this comparison.',75,214,1100,75,33,INK,true);
bullets(s,['It achieved 66.11% mAP50–95 and 76.81% micro F1 on the test set.','It left 286 objects without a matching detection, compared with 364 for YOLO26.','Its 70.58% recall still leaves 406 missed or wrongly classified objects.'],{x:75,y:323,w:1110,gap:97,size:28});
notes(s,'Conclusion answers the research objective directly. RF-DETR is the candidate we would carry forward for further evaluation. The remaining 406 false negatives include 120 wrong-species localized matches plus 286 unmatched ground-truth objects. A good AP score alone does not establish reliable animal counts. Source: final report and metric snapshot.');

s=base('Conclusions','Limitations');
bullets(s,['One split and one random seed, without repeated-run uncertainty.','The models differed in resolution, sampling and training duration.','Only 14 small test boxes and no independent deployment test.','We evaluated three neural models. A traditional baseline is still missing.'],{x:75,y:211,w:1110,gap:103,size:28});
notes(s,'Interpretation is limited to complete training recipes on the audited dataset. No fair three-model latency ranking is possible from archived timing protocols. The project guideline asks for traditional and neural models; the experiments to date include only neural detectors. The small-object denominator is 14/1,380. Known leakage risks were mitigated, not all possible scene/photographer/pretraining relationships.');

s=base('Future work','Next experiments and longer-term work');
text(s,'Next experiments',75,211,1110,45,29,O,true);
bullets(s,['Add a HOG + SVM species classifier on labeled squirrel crops.','Repeat runs and control sampling and training-budget differences.','Test more small objects and images from independent camera sources.'],{x:75,y:274,w:1110,gap:82,size:26});
text(s,'Longer term',75,548,1110,40,29,O,true);text(s,'Use video tracking to build reviewed identity labels for squirrel re-identification.',100,599,1090,48,26);
notes(s,'These are proposed experiments, not completed results. HOG + SVM on ground-truth crops is a separate species-classification baseline, not directly equivalent to full-image detection mAP. A classical detection baseline would require a proposal/sliding-window and localization evaluation. Re-identification requires dedicated identity labels and identity-disjoint evaluation.');

// Acknowledgments and close.
s=base('Acknowledgments','Team and references');
text(s,'Sunil Shrestha · Md Abu Bakar Siddique · Lorenzo Tantalo',75,204,1120,48,27,INK,true);
text(s,'Thanks to the image contributors and the authors of the models and tools.',75,278,1120,57,25,GRAY);
text(s,'RF-DETR: Robinson et al.  ·  arxiv.org/abs/2511.09554\nYOLO26: Ultralytics  ·  arxiv.org/abs/2606.03748\nYOLOv5: github.com/ultralytics/yolov5\nCOCO evaluation: Lin et al.  ·  arxiv.org/abs/1405.0312',75,372,1120,181,23);
text(s,'Photo credits: skitterbug, eebee, Alex and sudomir (CC BY).',75,589,1120,41,22,GRAY);
notes(s,'Photo URLs and transformations are documented in resources/presentation/README.md and the relevant slide notes. RIT palette: https://www.rit.edu/brandportal/colors. Roboto font: https://github.com/google/fonts/tree/main/ofl/roboto (SIL Open Font License). All reported numbers derive from the archived results report and metric snapshot. Proposed speaking allocation for rehearsal: agree among team members rather than implying unverified individual experiment roles.');

s=p.slides.add();s.background.fill=INK;shape(s,0,0,18,720,O);
text(s,'Thank you',75,204,1100,105,66,WHITE,true);
text(s,'Questions?',78,348,1090,60,34,O);
text(s,'Squirrel detection and species classification',78,497,1090,45,26,WHITE);
text(s,'Sunil Shrestha · Md Abu Bakar Siddique · Lorenzo Tantalo',78,558,1090,40,22,'#D0D3D4');
notes(s,'Questions. We can discuss data auditing, transfer learning, threshold selection, detection metrics, the remaining misses, and the planned classical baseline.');

if(p.slides.items.length!==19)throw Error('Main talk requires 19 slides.');
const deckSummary=await appendBackupSlides(p,{ROOT});
if(p.slides.items.length!==27)throw Error('Expected 19 main + 8 backup slides.');
await fs.mkdir(path.join(BUILD,'render'),{recursive:true});
for(let i=0;i<p.slides.items.length;i++){
 const blob=await p.export({slide:p.slides.items[i],format:'png',scale:1});
 await fs.writeFile(path.join(BUILD,'render',`${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await blob.arrayBuffer()));
}
await(await PresentationFile.exportPptx(p)).save(path.join(BUILD,'candidate.pptx'));
await fs.writeFile(path.join(BUILD,'outline.ndjson'),(await p.inspect({kind:'slide,textbox,table,chart,notes',maxChars:200000})).ndjson);
console.log(JSON.stringify(deckSummary));
