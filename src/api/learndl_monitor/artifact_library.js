/* Shared artifact catalog views for project and mail archives. */
function mountArtifactLibrary(root, options) {
const {token, other, managing, comparison, prefix = '/api/'} = options;
const modelPage = !options.mail;
const $ = id => root.querySelector('#'+id);
const filters = new URLSearchParams(options.query ?? location.search), bindings = new WeakMap();
const state = options.state || {};
const events = new AbortController();
let previewRequest;
let lang=options.language;
let rows=[], models={}, shown=[], active='', activeModel='', activeBuild=null, version='', blobURL='', loaded=false;
const MAIL_PAGE_SIZE=50;
let mailPage=0;
const selectedMail=new Set();
const tr=(zh,en)=>lang==='en'?en:zh;
const terms={
 cancel:['取消','Cancel'], goTo:['转到','Go to'], invert:['反选','Invert selection'], batchRename:['批量改名','Reset selected numbers to 1'],
 operationHistory:['操作历史','Operation history'], undo:['撤销最近操作','Undo latest operation'], undone:['已撤销','Undone'], invalidDate:['请输入有效日期范围','Enter a valid date range'],
 manageModels:['管理模型','Manage models'], backPreview:['返回模型预览','Back to model preview'],
 manageMail:['管理邮件','Manage mail'], backMail:['返回邮件预览','Back to mail preview'],
 visibility:['预览','Preview'], lifecycleState:['生命周期','Lifecycle'], updateState:['自动更新','Auto update'],
 serverSize:['服务器占用','Server size'], snapshotSize:['快照占用','Snapshot size'],
 hide:['隐藏','Hide'], show:['恢复显示','Show'], hidden:['已隐藏','Hidden'], visible:['可见','Visible'],
 restore_archive:['恢复归档','Restore from archive'], rename:['改名','Rename'], renumber:['修改编号','Renumber'],
 modelName:['模型名','Model name'], targetValue:['目标名称或编号','New name or number'],
 reviewChanges:['预览更改','Review changes'], applyChanges:['应用更改','Apply changes'],
 selectVisible:['勾选当前结果','Select visible builds'], allModels:['全部模型','All models'],
 managementFilter:['模型来源、版本与状态','Model source, build and status'], buildList:['模型版本列表','Model builds'], noSelection:['请先选择模型。','Select one or more models.'],
 resumeMove:['继续未完成的移动','Resume pending move'],
 done:['成功','Done'], pendingChange:['待处理','Pending'], versionState:['状态','Status'],
 title:modelPage?['模型预览','Model Preview']:['邮件档案','Mail Archive'],
 search:modelPage?['搜索模型或文件','Search models or files']:['搜索主题或脚本','Search subjects or scripts'],
 host:['来源','Source'], allHosts:['全部来源','All sources'], status:['执行状态','Execution status'],
 allMailTypes:['全部邮件类型','All mail types'],
 allStatus:['全部状态','All statuses'], view:['视图','View'], active:['当前','Active'],
 archived:['已归档','Archived'], trash:['回收站','Trash'], refresh:['刷新','Refresh'],
 loading:['正在加载记录…','Loading records…'], loadFailed:['记录加载失败','Could not load records'],
 catalogError:['无法载入目录','Could not load the catalog'], actionError:['操作失败','Action failed'],
 selectMail:['选择一条记录查看详情。','Select a record to view its details.'],
 selectModel:['选择一个模型查看结果。','Select a model to view its results.'],
 noMail:['没有符合条件的记录。','No matching records.'], noModel:['没有符合条件的模型。','No matching models.'],
 previewLoading:['正在加载预览…','Loading preview…'],
 previewEmpty:['文件没有可预览的内容。','The file has no content to preview.'],
 desktopOnly:['仅可在运行服务的电脑上使用','Available only on the computer running the service'],
 zoomIn:['放大','Zoom in'], zoomOut:['缩小','Zoom out'], pdfPage:['PDF 页','PDF page'],
 startOrOpen:['启动或打开','Start or open'],
 selectFile:['选择一个文件预览，或选择 TensorBoard / Optuna 启动。','Select a file to preview or choose TensorBoard / Optuna to launch.'],
 layout:['布局','Layout'], below:['下方预览','Preview below'], right:['右侧预览','Preview on right'],
 sort:['排序','Sort'], originalOrder:['原始顺序','Original order'],
 newestMail:['邮件时间从新到旧','Newest emails first'], oldestMail:['邮件时间从旧到新','Oldest emails first'],
 subjectOrder:['按主题排序','Sort by subject'], subject:['主题','Subject'],
 newestCreated:['最新创建','Newest created'], newestTrained:['最新训练','Latest training'],
 newestTested:['最新测试','Latest test'],
 collapseSidebar:modelPage?['收起模型列表','Collapse model list']:['收起邮件列表','Collapse mail list'],
 expandSidebar:modelPage?['展开模型列表','Expand model list']:['展开邮件列表','Expand mail list'],
 resizeSidebar:modelPage?['调整模型列表宽度','Resize model list']:['调整邮件列表宽度','Resize mail list'], expandDetails:['全部展开','Expand all'],
 collapseDetails:['全部折叠','Collapse all'], modelInfo:['模型信息','Model information'],
 modelFiles:['模型文件','Model files'], filePreview:['预览窗口','Preview'], noRecord:['暂无记录','No record yet'],
 openFile:['打开文件','Open file'], noPreview:['此文件请使用系统应用打开。','Open this file in its desktop application.'],
 confirmFile:['在运行本服务的电脑上用系统默认应用打开此文件？','Open this file in the default application on the computer running this service?'],
 lastTestInfo:['最后测试','Last test'], truncatedModel:['预览已截断，可打开完整文件。','Preview truncated. Open the full file to continue reading.'],
 type:['模型类型','Model type'], module:['架构','Architecture'], stage:['生命周期阶段','Lifecycle stage'],
 modelCount:['模型数量','Model count'], modelDateCount:['模型日期数','Model dates'],
 submodels:['子模型','Submodels'], inputType:['Input 类型','Input type'],
 inputDetails:['Input 明细','Input details'], modelConfig:['模型参数','Model configuration'],
 short:['短测','Short test'], experiment:['实验产物','Experiment artifacts'], dateField:['日期字段','Date field'],
 from:['开始日期','From date'], to:['结束日期','To date'], unknown:['未知','Unknown'], yes:['是','Yes'], no:['否','No'],
 any:['全部','All'], allTypes:['全部类型','All types'], allModules:['全部架构','All architectures'],
 allStages:['全部阶段','All stages'], allExperiments:['全部实验产物','All experiment artifacts'],
 hasExperiment:['有实验产物','Has experiment artifacts'], noExperiment:['无实验产物','No experiment artifacts'],
 dateUnknown:['时间未知','Unknown time'], clearFilters:['清除筛选','Clear filters'], initial_training:['开始训练','First training started'],
 last_train:['最后训练','Last training completed'], last_test:['最后测试','Last test completed'],
 resume_training:['恢复训练汇总','Resumed training summary'], coverage:['交易日期范围','Trading date range'],
 cumulative:['累计覆盖范围','Cumulative range'], resumes:['恢复次数','Resume count'], estimated:['估算','Estimated'],
 propertyStatus:['状态','Status'], started:['开始时间','Started'], finished:['结束时间','Finished'],
 provenance:['来源依据','Evidence'], firstResume:['首次恢复','First resume'], runId:['运行 ID','Run ID'],
 file_created:['文件创建时间','File creation time'], file_modified:['文件修改时间','File modification time'],
 operation_log:['操作日志','Operation log'], training_history:['训练历史','Training history'],
 exploration:['探索','Exploration'], validation:['验证','Validation'], production:['生产','Production'],
 success:['成功','Success'], failed:['失败','Failed'], skipped:['跳过','Skipped'], running:['进行中','Running'],
 taskStarted:['已启动','Started'], gitUpdated:['Git 已更新','Git updated'], waiting:['等待中','Waiting'],
 alert:['告警','Alert'], cancelled:['已取消','Cancelled'], paused:['已暂停','Paused'],
 manualHide:['手动隐藏','Manually hidden'], skippedFilter:['已跳过','Skipped'], waitingFilter:['等待','Waiting'],
 flaggedOnly:['仅看已标记','Flagged only'], mailOpen:['打开','Open'],
 hideMail:['隐藏','Hide'], unhideMail:['取消隐藏','Unhide'], flagMail:['标记','Flag'], unflagMail:['取消标记','Unflag'],
 interrupted:['中断','Interrupted'], completed:['已完成','Completed'], sent:['已发送','Sent'],
 pending:['待处理','Pending'], queued:['已排队','Queued'], prepared:['已准备','Prepared'],
 modelFolder:['打开模型文件夹','Open model folder'], folder:['打开所在文件夹','Open containing folder'],
 confirmFolder:['在运行本服务的电脑打开文件夹？选择取消可查看路径。','Open the folder on the computer running this service? Choose Cancel to display its path.'],
 metadata:['元数据','Metadata'], configurations:['配置','Configuration'], logs:['日志','Logs'], results:['结果文件','Result files'],
 history:['旧配置与日志批次','Legacy configuration and log batch'], build:['模型版本','Model build'], latest:['最新','Latest'],
 htmlRun:['运行日志','Run log'], htmlTraining:['训练','Training'],
 htmlResumeTraining:['恢复训练','Resumed training'], htmlTesting:['测试','Testing'],
 backfill:['历史补投','Historical backfill'], incomplete:['部分文件尚未到达','Some files have yet to arrive'],
 clear:['清空选择','Clear selection'], selectPage:['全选当前页','Select all on this page'],
 select:['选择','Select'], restore:['恢复','Restore'], purge:['彻底删除','Permanently delete'],
 archive:['归档','Archive'], unarchive:['取消归档','Unarchive'], delete:['移到回收站','Move to Trash'],
 processed:['已处理','Processed'], download:['下载','Download'], worksheet:['工作表','Worksheet'],
 loadSheet:['正在加载工作表…','Loading worksheet…'], sheetLimit:['预览最多显示前 40 行、20 列。','Preview limited to the first 40 rows and 20 columns.'],
 related:['查阅相关邮件','View related mail'], runFilter:['当前按关联运行筛选。','Filtered by related run.'],
 noChapters:['没有关联的运行章节。','No matching run chapters.'],
 previous:['上一页','Previous'], next:['下一页','Next'], mustRestore:['从回收站恢复后即可查看。','Restore the item from Trash to view it.'],
 requested:['待提交','Awaiting submission'], isolated:['已隔离','Isolated'], disabled:['未启用 SMTP','SMTP disabled'],
 modelRun:['模型运行','Model run'], smtp:['SMTP 状态','SMTP status'], missing:['缺失附件','Missing attachments'],
 body:['正文','Body'], original:['原始邮件','Original email'], start:['启动或打开','Start or open'],
 mailInfo:['邮件信息','Mail information'], mailBody:['邮件正文','Message body'], mailAttachments:['邮件附件','Attachments'],
 attachmentMode:['附件点击方式','Attachment click action'], previewAttachment:['预览附件','Preview attachment'],
 openAttachment:['打开附件','Open attachment'], noAttachments:['无附件。','No attachments.'], noBody:['无正文。','No message body.'],
 htmlPopupBlocked:['请允许此页面打开新标签页。','Allow this site to open a new tab.'],
 mailType:['邮件类型','Mail type'], mailTime:['归档时间','Archive time'], mailTask:['任务','Task'], mailScript:['脚本','Script'],
 outbound:['外发','Outbound'],
 From:['发件人','From'], To:['收件人','To'], Cc:['抄送','Cc'], Date:['邮件时间','Message date'],
 research:['研究','Research'], daily:['日更','Daily update'], weekly:['周更','Weekly update'],
 data_update:['数据更新','Data update'], watchdog:['Watchdog 告警','Watchdog alert'],
 non_production_model_update:['非生产模型更新','Non-production Model Update'],
 maintenance:['系统维护','Maintenance'], storage:['存储报告','Storage report'], other:['其他','Other'],
 stop:['停止','Stop'], ready:['实例尚未就绪','The instance is not ready'],
 stopped:['实例已停止。','Instance stopped.'], openInstance:['打开实验实例','Open experiment instance'],
 nn:['神经网络','Neural network'], boost:['提升树','Boosting'], factor:['因子','Factor'], linear:['线性模型','Linear model'],
};
const t=key=>terms[key]?.[lang==='en'?1:0]??key;
const element=(tag,value)=>{const e=document.createElement(tag);if(value)e.textContent=value;return e;};
function literal(tag,value){
 const node=element(tag);
 node.translate=false;
 node.textContent=value??'';
 return node;
}
const localized=(e,fn,attr)=>{
 const update=attr?()=>e.setAttribute(attr,fn()):()=>{e.textContent=fn();};
 if(!bindings.has(e))bindings.set(e,[]);
 bindings.get(e).push(update);
 e.dataset.localized='';
 update();
 return e;
};
const label=(tag,key)=>localized(element(tag),()=>t(key));
const button=(value,fn)=>{
 const b=element('button');b.type='button';
 if(typeof value==='function')localized(b,value);else b.textContent=value;
 b.onclick=()=>Promise.resolve().then(fn).catch(e=>setNotice(()=>t('actionError')+' · '+e.message));
 return b;
};
const action=(key,fn)=>button(()=>t(key),fn);
const desktopAction=(key,fn)=>{
 const control=action(key,fn);
 if(guest){
  control.disabled=true;
  localized(control,()=>t('desktopOnly'),'title');
  localized(control,()=>t('desktopOnly'),'aria-description');
 }
 return control;
};
const guest = document.documentElement.dataset.monitorRole === 'guest';
function notice(value){
 ($('notice')||$('management-error')).textContent=typeof value==='function'?value():value;
 if(typeof value==='function')localized($('notice')||$('management-error'),value);
}
function setNotice(value){
 bindings.delete($('notice')||$('management-error'));
 notice(value);
}
const count=(total,noun)=>lang==='zh'?total+' '+noun[0]:total+' '+(total===1?noun[1]:noun[2]);
const items=total=>count(total,['项','item','items']);
const formatDate=value=>new Date(value).toLocaleString(lang==='en'?'en-US':'zh-CN');
const batchDate=batch=>{
 const match=batch.match(/^(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)(\d\d)/);
 return match?formatDate(`${match[1]}-${match[2]}-${match[3]}T${match[4]}:${match[5]}:${match[6]}Z`):batch;
};
async function api(path,body){
 const response=await fetch(prefix+path.slice('/api/'.length),{method:body?'POST':'GET',headers:{Authorization:'Bearer '+(typeof token === 'function' ? token() : token),'Content-Type':'application/json'},body:body?JSON.stringify(body):undefined,signal:events.signal});
 if(!response.ok){
  const error=await response.json().catch(()=>null);
  throw Error(error?.error||'HTTP '+response.status);
 }
 return response;
}
const url=(path,params)=>path+'?'+new URLSearchParams(params);
function option(value,key=value){return localized(new Option('',value),()=>t(key));}
function setOptions(id,values,empty='any',{labels=false}={}){
 const select=$(id), value=select.value;
 const choices=Array.from(new Set(values)).filter(Boolean).sort();
 select.replaceChildren(option('',empty),...choices.map(key=>{
  if(labels)return option(key);
  const entry=literal('option',key);
  entry.value=key;
  return entry;
 }));
 select.value=Array.from(select.options).some(o=>o.value===value)?value:'';
}
function field(id,key,tag='select'){
 const e=element(tag);e.id=id;
 localized(e,()=>t(key),'aria-label');
 return e;
}
const modelFields={type:'module_type',module:'module',stage:'stage',short:'short_test'};
const filterLabels={type:'allTypes',module:'allModules',stage:'allStages',short:'short'};
const modelSortOptions={original:'originalOrder',created_at:'newestCreated',last_train:'newestTrained',last_test:'newestTested'};
const mailSortOptions={newest:'newestMail',oldest:'oldestMail',subject:'subjectOrder'};
const mutedMailStatuses=['taskStarted','gitUpdated','skipped'];
let mailMatches=[], mailAnnotationRevision=0;
const pendingMailAnnotations=new Set();
function setupModelLayout(){
 const layout=root.querySelector('.layout');
 const preference=comparison?'learndl-model-compare-':'learndl-model-preview-';
 layout.dataset.layout=options.layout;
 const preview=element('section');preview.id='model-file-detail';preview.className='panel';preview.hidden=true;
 if(!comparison)layout.append(preview);
 setupSidebar(preference,232);
 $('list-header').after(sortControl('model-sort',preference,modelSortOptions,'last_train'));
}
function sortControl(id,preference,choices,defaultOrder){
 const sort=field(id,'sort');
 sort.append(...Object.entries(choices).map(([value,key])=>option(value,key)));
 sort.value=localStorage.getItem(preference+'sort')||defaultOrder;
 if(!sort.value)sort.value=defaultOrder;
 sort.onchange=()=>{
  localStorage.setItem(preference+'sort',sort.value);
  mailPage=0;selectedMail.clear();
  render();
  $('items').scrollTop=0;
 };
 const sortLabel=element('label');sortLabel.className='list-sort';
 sortLabel.append(label('span','sort'),sort);
 return sortLabel;
}
function setupSidebar(preference,initialWidth){
 const layout=root.querySelector('.layout'), list=$('list-panel'), header=$('list-header');
 layout.classList.add('model-layout');
 list.classList.add('model-list');
 header.className='row model-list-header';
 const splitter=field('model-splitter','resizeSidebar','div');
 splitter.className='monitor-resize-width';
 list.after(splitter);
 bindPanelResize(splitter,list,{axis:'x',owner:layout,property:'--sidebar-width',key:preference+'width',
  initial:()=>initialWidth,min:168,max:()=>Math.max(168,Math.floor(layout.clientWidth*.38))});
 const heightHandle=$('list-height-handle');
 localized(heightHandle,()=>tr('调整列表高度','Resize list height'),'aria-label');
 bindPanelResize(heightHandle,$('items'),{axis:'y',property:'--sidebar-list-height',key:preference+'height',
  min:72,max:()=>Math.max(72,Math.floor(innerHeight*.78))});
 const toggle=element('button');
 toggle.type='button';toggle.id='sidebar-toggle';toggle.className='monitor-sidebar-toggle';
 toggle.setAttribute('aria-controls','items');
 toggle.append(localized(element('span'),()=>modelPage?tr('模型列表','Model list'):tr('邮件列表','Mail list')));
 header.prepend(toggle);
 const collapsedKey=preference+'collapsed';
 if(options.mail&&localStorage.getItem(collapsedKey)===null)localStorage.setItem(collapsedKey,'0');
 const updateLabel=bindSidebarToggle(layout,toggle,collapsedKey,
  collapsed=>t(collapsed?'expandSidebar':'collapseSidebar'));
 toggle.dataset.localized='';
 bindings.set(toggle,[updateLabel]);
}

function savePage(){
 const controls={};
 for(const el of root.querySelectorAll('input[id],select[id]'))
  if(el.id!=='language'&&!el.id.startsWith('management-'))controls[el.id]=el.type==='checkbox'?el.checked:el.value;
 Object.assign(state,{controls,active,activeModel,activeBuild,scroll:scrollY,
  managementFilters,checked:[...managementChecked]});
}
function restorePage(){
 active=filters.get('file')||state.active||'';
 activeModel=filters.get('model')||state.activeModel||'';
 activeBuild=filters.get('build')||state.activeBuild||null;
 restoreControls();
 managementFilters=state.managementFilters||{};managementChecked=new Set(state.checked||[]);
}
function restoreControls(){
 for(const [id,value] of Object.entries(state.controls||{})){
  const el=$(id);
  if(!el||id==='language'||id==='model-sort'||id==='view'&&filters.has('archived'))continue;
  if(el.type==='checkbox')el.checked=value;
  else el.value=value;
 }
}
let managementFilters={},managementChecked=new Set();
const managementColumnsKey='learndl-model-management-columns';
const managementWidthsKey='learndl-model-management-widths';
let managementExpanded=localStorage.getItem(managementColumnsKey)==='1';
let managementWidths={};
try{managementWidths=JSON.parse(localStorage.getItem(managementWidthsKey))||{};}catch{}
function toggleManagement(){options.toggleMailManagement();}
document.addEventListener('click',event=>{
 if(!event.target.closest('.column-dropdown'))for(const menu of root.querySelectorAll('.column-menu'))menu.hidden=true;
},{signal:events.signal});
function modal(title){
 const node=element('dialog'),body=element('div');node.append(element('h2',title),body);
 node.append(action('cancel',()=>node.close()));
 node.onclose=()=>node.remove();root.append(node);node.showModal();return {node,body};
}
function compactModelValue(value){
 if(Array.isArray(value))return '['+value.map(compactModelValue).join(', ')+']';
 if(value!==null&&typeof value==='object'){
  return '{'+Object.entries(value).map(([key,item])=>JSON.stringify(key)+': '+compactModelValue(item)).join(', ')+'}';
 }
 return JSON.stringify(value);
}
function modelConfigValue(value){
 if(typeof value==='string')return literal('span',value);
 const compact=compactModelValue(value);
 if(value===null||typeof value!=='object'||compact.length<=96)return literal('span',compact);
 const entries=Object.entries(value);
 const expandable=element('details');
 const noun=entries.length===1?' entry':' entries';
 expandable.append(element('summary',tr(entries.length+' 项',entries.length+noun)));
 expandable.addEventListener('toggle',()=>{
  if(!expandable.open||expandable.childElementCount>1)return;
  const fields=element('dl');
  for(const [key,item] of entries){
   const field=element('dd');
   field.append(modelConfigValue(item));
   fields.append(literal('dt',Array.isArray(value)?'['+key+']':key),field);
  }
  expandable.append(fields);
 });
 return expandable;
}
async function showModelConfig(model){
 const {node,body}=modal(tr('模型参数','Model configuration'));
 node.classList.add('model-config-dialog');
 const message=element('p',tr('正在加载已保存的配置…','Loading saved configuration…'));
 body.append(literal('p',[model.name,model.build].filter(Boolean).join(' · ')),message);
 try{
  const response=await api(url('/api/model-management',{config:model.id}));
  const {config}=await response.json();
  if(!node.open)return;
  message.remove();
  body.classList.add('model-config-details');
  const files=Object.entries(config);
  if(!files.length)body.append(element('p',tr('这个版本没有保存配置。','No saved configuration for this build.')));
  for(const [filename,values] of files){
   const file=element('details');file.open=true;file.append(literal('summary',filename));
   const groups=new Map();
   for(const [key,value] of Object.entries(values)){
    const group=key.includes('.')?key.split('.')[0]:filename;
    if(!groups.has(group))groups.set(group,[]);
    groups.get(group).push([key,value]);
   }
   for(const [group,entries] of groups){
    const section=element('details');section.open=group===filename||group==='model';
    section.append(literal('summary',group+' · '+entries.length));
    const fields=element('dl');
    for(const [key,value] of entries){
     const field=element('dd');
     field.append(modelConfigValue(value));
     fields.append(literal('dt',key),field);
    }
    section.append(fields);file.append(section);
   }
   body.append(file);
  }
 }catch(error){
  if(node.open)message.textContent=error.message;
 }
}

function managementColumnWidths(table, columns){
 const slots=element('colgroup');
 table.prepend(slots);
 const sizes=new Map();
 const clamp=width=>Math.max(48,Math.min(900,width));
 function resize(key,width){
  const slot=sizes.get(key);
  slot.width=clamp(width);
  slot.col.style.width=slot.width+'px';
  slot.handle?.setAttribute('aria-valuenow',slot.width);
  table.style.width=[...sizes.values()].reduce((sum,item)=>sum+item.width,0)+'px';
 }
 function save(){
  localStorage.setItem(managementWidthsKey,JSON.stringify(managementWidths));
 }
 for(const [key,heading,defaultWidth] of columns){
  const col=element('col');
  slots.append(col);
  const slot={col,width:0};
  sizes.set(key,slot);
  if(heading){
   const handle=element('span');
   handle.className='management-column-resize';
   handle.tabIndex=0;
   handle.setAttribute('role','separator');
   handle.setAttribute('aria-orientation','vertical');
   handle.setAttribute('aria-valuemin','48');
   handle.setAttribute('aria-valuemax','900');
   handle.setAttribute('aria-label',tr('调整列宽','Resize column')+' · '+heading.textContent);
   heading.title=heading.textContent;
   heading.append(handle);slot.handle=handle;
   let start;
   handle.onpointerdown=event=>{
    if(!event.isPrimary||event.button!==0)return;
    event.preventDefault();
    start={pointer:event.pointerId,x:event.clientX,width:slot.width};
    handle.setPointerCapture(event.pointerId);
   };
   handle.onpointermove=event=>{
    if(start?.pointer===event.pointerId)resize(key,start.width+event.clientX-start.x);
   };
   handle.onlostpointercapture=()=>{
    if(!start)return;
    managementWidths[key]=slot.width;
    start=null;save();
   };
   handle.onkeydown=event=>{
    if(!['ArrowLeft','ArrowRight'].includes(event.key))return;
    event.preventDefault();
    resize(key,slot.width+(event.key==='ArrowLeft'?-16:16));
    managementWidths[key]=slot.width;save();
   };
  }
  const saved=managementWidths[key];
  resize(key,typeof saved==='number'&&Number.isFinite(saved)?saved:defaultWidth);
 }
}
async function confirmOperation(operation,items){
 const {node,body}=modal(t(operation));
 const plan=await (await api('/api/action',{action:'plan_models',operation,items})).json();
 for(const item of plan)body.append(element('p',[item.name,item.source,item.target,item.error].filter(Boolean).join(' → ')));
 const valid=plan.filter(item=>item.ok).map(item=>({...items.find(row=>row.id===item.id),target:item.target}));
 const apply=button(()=>t('applyChanges')+' · '+valid.length,async()=>{
  apply.disabled=true;
  try{const result=await (await api('/api/action',{action:'apply_models',operation,items:valid})).json();
   node.close();if(managing)await renderManagement();else await refresh();
   if(result.some(item=>!item.ok))setNotice(result.filter(item=>!item.ok).map(item=>item.error).join('\n'));
  }catch(error){body.append(element('p',error.message));apply.disabled=false;}
 });
 apply.disabled=!valid.length;body.append(apply);
}
async function showHistory(){
 const {body}=modal(t('operationHistory'));
 const records=await (await api('/api/action',{action:'history_models'})).json();
 body.append(action('undo',async()=>{
  const proposed=await (await api('/api/action',{action:'undo_models'})).json();
  const {node,body:review}=modal(t('undo'));
  for(const item of proposed.changes)review.append(element('p',[item.source,item.target,item.error].filter(Boolean).join(' → ')));
  if(proposed.error)review.append(element('p',proposed.error));
  const apply=action('applyChanges',async()=>{
   apply.disabled=true;
   try{const result=await (await api('/api/action',{action:'undo_models',apply:true,operation_id:proposed.id})).json();
    if(!result.ok)throw Error(result.error||result.changes.map(item=>item.error).filter(Boolean).join('\n'));
    node.close();await renderManagement();
   }catch(error){review.append(element('p',error.message));}
  });apply.disabled=!proposed.ok;review.append(apply);
 }));
 for(const row of records.reverse()){
  const section=element('details');
  section.append(element('summary',[formatDate(row.time),row.entry,t(row.action),row.changes.length,row.undone?t('undone'):''].join(' · ')));
  for(const change of row.changes)section.append(element('p',
   [change.row.host,change.row.build,change.source,change.target,
    tr('隐藏 ','Hidden ')+change.row.hidden+' → '+change.hidden].join(' · ')));
  body.append(section);
 }
}
async function refreshManagement(force=false){
 if(refreshing&&!force)return;
 refreshing=true;
 try{await renderManagement();}
 catch(error){$('management-error').textContent=t('catalogError')+' · '+error.message;}
 finally{refreshing=false;}
}
const serverActions={
 pause:['停止自动更新','Pause auto update'], enable:['恢复自动更新','Enable auto update'],
 archive:['完整归档','Full archive'], retire:['作废','Retire'], purge:['永久删除','Delete permanently'],
 restore_archive:['恢复服务器模型','Restore server model'],
 rename:['更改服务器模型名称','Rename server model'],
 renumber:['更改服务器模型编号','Renumber server model'],
};
const ticketStates={
 draft:['待确认','Awaiting confirmation'],queued:['等待服务器回执','Awaiting server receipt'],
 succeeded:['已完成','Completed'],rejected:['已拒绝','Rejected'],
};
function ticketTitle(ticket){return tr(...serverActions[ticket.operation]);}
const danger=op=>op==='retire'||op==='purge';
const sizeText=value=>value==null?'—':value>=1073741824?(value/1073741824).toFixed(2)+' GiB':(value/1048576).toFixed(1)+' MiB';
function canRequest(row,op){
 if(row.production||row.stage==='production'||row.last_ticket?.status==='queued')return false;
 if(row.retired_at)return op==='purge'&&!row.scheduled&&!row.downstream?.length&&Date.now()>=Date.parse(row.retired_at)+7*86400000;
 if(op==='purge')return false;
 if(op==='retire'||op==='archive'){
  if(row.scheduled||row.downstream?.length)return false;
  return op==='retire'||!row.server_archived&&!row.invalid;
 }
 if(row.invalid)return false;
 if(op==='restore_archive')return row.server_archived!==false;
 if(row.server_archived)return false;
 if(op==='enable')return Boolean(row.paused);
 if(op==='pause')return !row.paused&&['nn','boost'].includes(row.module_type);
 return true;
}
function openModelTicket(ticket){
 const {body}=modal(ticketTitle(ticket));
 body.append(element('p',[ticket.host,ticket.build,tr(...ticketStates[ticket.status])].join(' · ')),
  element('p',ticket.name+' → '+ticket.target),
  element('p',tr('工单号','Ticket ID')+' · '+ticket.id));
 if(ticket.value)body.append(element('p',ticket.value));
 if(ticket.error)body.append(element('p',ticket.error));
 if(ticket.result?.retired_at)body.append(element('p',tr('作废时间','Retired')+' · '+formatDate(ticket.result.retired_at)));
 if(ticket.status==='draft')body.append(element('p',tr('请从模型行重新核对并提交。','Review and submit from the model row.')));
}
function modelTicketHistory(tickets){
 const {body}=modal(tr('服务器工单历史','Server ticket history'));
 if(!tickets.length){body.append(label('p','noRecord'));return;}
 for(const ticket of [...tickets].reverse()){
  const item=button([formatDate(ticket.created_at),ticketTitle(ticket),ticket.target,ticket.build,
   tr(...ticketStates[ticket.status])].join(' · '),()=>openModelTicket(ticket));
  const line=element('p');line.append(item);body.append(line);
 }
}
function createModelTicket(rows,op){
 const {node,body}=modal(tr(...serverActions[op]));
 const risk=danger(op), steps=risk?3:op==='archive'?2:1;
 const info=element('div');info.className='ticket-builds';
 for(const row of rows){
  const line=element('section');
  line.append(literal('strong',row.server_name||row.name),literal('p',[row.host,row.build,row.fingerprint].join(' · ')),
   element('p',[row.started?formatDate(row.started):'',row.updateState,t('serverSize')+' '+sizeText(row.server_bytes),
    'snapshot '+sizeText(row.snapshot_bytes)].filter(Boolean).join(' · ')));
  if(row.downstream?.length)line.append(element('p',tr('依赖本模型的下游','Downstream')+' · '+row.downstream.join(', ')));
  if(!row.observed_at)line.append(element('p',tr('服务器执行前将核实状态和依赖。','Server status and dependencies will be verified before execution.')));
  else line.append(element('small',tr('服务器盘点','Server inventory')+' · '+formatDate(row.observed_at)));
  info.append(line);
 }
 const total=rows.every(r=>r.snapshot_bytes!=null)?rows.reduce((sum,r)=>sum+r.snapshot_bytes,0):null;
 const value=element('input'),proof=element('input');
 value.maxLength=500;
 const target=rows[0].server_name||rows[0].name;
 const phrase=op==='purge'?'删除 '+target+' '+rows[0].fingerprint.slice(-8):
  rows.length===1?'作废 '+target:'作废 '+rows.length+' 个构建';
 const actionText=tr(...serverActions[op]);
 function render(step){
  body.replaceChildren(element('p',step+' / '+steps+' · '+items(rows.length)),info);
  if(op==='archive')body.append(element('p',tr('移出服务器活动目录，保留全部快照。恢复后默认停更。','Move out of active storage with snapshots. Restores start paused.')));
  if(op==='pause')body.append(element('p',tr('当前任务可完成。停更可能影响下游数据更新。','Running work can finish. Downstream inputs may fall behind.')));
  if(op==='restore_archive')body.append(element('p',tr('恢复后默认停更。','Automatic updates start paused.')));
  if(risk){
   const warning=element('p',op==='retire'?tr('永久作废，保留权重和报告。移除整个 snapshot 和该构建的旧完整包。重现需重新训练和测试。','Retire permanently. Keep weights and reports, remove snapshots and older full packages. Reproduction requires retraining and testing.'):
    tr('永久删除服务器归档和本机研究副本。仅保留审计记录。','Permanently remove the server archive and local research copy. Audit records remain.'));
   warning.className='ticket-warning';body.append(warning);
   if(op==='retire')body.append(element('p',tr('将移除的快照原始大小','Snapshot bytes to omit')+' · '+sizeText(total)));
   if(step===2){
    const label=element('label',tr('原因（必填）','Reason (required)'));label.append(value);body.append(label);
   }
   if(step===3){
    body.append(element('p',value.value),literal('code',phrase));
    const label=element('label',tr('输入上方完整文本','Type the exact phrase above'));label.append(proof);body.append(label);
   }
  }else if(['rename','renumber','restore_archive'].includes(op)){
   const label=element('label',op==='restore_archive'?tr('恢复名称，留空使用原名','Restore name (optional)'):
    op==='rename'?tr('新名称，可带 @编号','New name with optional @number'):tr('目标编号，1 表示无后缀','Number (1 removes suffix)'));
   label.append(value);body.append(label);
  }
  const submit=button(step<steps?tr('核对并继续','Review and continue'):tr('确认','Confirm')+' · '+actionText,async()=>{
   if(step<steps){render(step+1);return;}
   submit.disabled=true;
   const errors=[];
   for(const row of rows){
    try{
     const ticket=await (await api('/api/action',{action:'create_model_ticket',id:row.id,operation:op,
      fingerprint:row.fingerprint,name:row.server_name||row.name,prior_ticket:row.last_success||null,
      value:value.value.trim(),count:rows.length})).json();
     await api('/api/action',{action:'confirm_model_ticket',id:ticket.id,confirmation:proof.value});
     managementChecked.delete(row.id);
    }catch(error){errors.push(row.name+' · '+error.message);}
   }
   if(errors.length)body.replaceChildren(element('p',tr('提交失败','Submission failures')), ...errors.map(e=>element('p',e)));
   else node.close();
   await refreshManagement(true);
  });
  if(risk&&step===steps)submit.className='ticket-danger';
  const check=()=>{submit.disabled=risk&&((step===2&&!value.value.trim())||(step===3&&proof.value!==phrase));};
  value.oninput=proof.oninput=check;check();body.append(submit);
 }
 render(1);
}
let managementSignature;
let managementRender=0;
const managementStateKey=(tickets,warnings,records)=>JSON.stringify([
 records.map(row=>[row.id,row.hidden,row.observed_at,row.retired_at&&canRequest(row,'purge')]),
 tickets.map(ticket=>[ticket.id,ticket.status]),
 warnings.map(warning=>[warning.id,warning.title,warning.fields.map(field=>[field.label,field.value])]),
]);
async function renderManagement(data){
 const pane=$('management');$('management-error').textContent='';
 const revision=++managementRender;
 const expanded=managementExpanded;
 const {records,tickets=[],ticket_host:ticketHost,warnings=[]}=data??await (
  await api(url('/api/model-management',expanded?{details:'1'}:{}))).json();
 if(revision!==managementRender||expanded!==managementExpanded)return;
 managementSignature=managementStateKey(tickets,warnings,records);
 const table=element('table'),head=table.createTHead(),titles=head.insertRow(),
 body=table.createTBody(),scroll=element('div'),toolbar=element('div'),countLabel=element('small');
 scroll.className='management-table';scroll.append(table);toolbar.className='toolbar';
 const statuses={production:['生产','Production'],enabled:['开启','Enabled'],paused:['停更','Paused'],short:['短测','Short test'],
  excluded:['策略排除','Excluded'],unfinished:['未完成首次训练','Fit incomplete'],inactive:['—','—'],blocked:['依赖阻塞','Blocked']};
 for(const row of records){
  row.visibility=t(row.hidden?'hidden':'visible');
  row.lifecycleState=row.retired_at||row.invalid?tr('已作废','Retired'):row.server_archived?tr('已归档','Archived'):
    row.external&&row.server_archived==null?tr('待核实','Unverified'):t(row.archived?'archived':'active');
  row.updateState=tr(...(statuses[row.auto_status]||[t('unknown'),t('unknown')]));
 }
 const columns=[['host','host','text',122],['name','modelName','text',210],['build','build','text',130],
 ['module_type','type','multi',92],['module','module','multi',111],['stage','stage','multi',92],
 ['short','short','multi',58],['started','initial_training','date',139],['visibility','visibility','multi',74],
 ['lifecycleState','lifecycleState','multi',106],['updateState','updateState','multi',124],
 ['server_bytes','serverSize','size',112],['snapshot_bytes','snapshotSize','size',106]];
 if(expanded)columns.push(
  ['model_num','modelCount','number',92],['model_dates','modelDateCount','number',104],
  ['submodels','submodels','text',150],['input_type','inputType','multi',104],
  ['input_details','inputDetails','text',255],['configuration','modelConfig','config',94]);
 const filterSection=element('details'), list=element('details'), fields=element('div');
 filterSection.className='catalog-filters';list.className='management-list';fields.className='management-fields';
 filterSection.open=pane.querySelector('.catalog-filters')?.open??false;
 list.open=pane.querySelector('.management-list')?.open??true;
 filterSection.append(label('summary','managementFilter'),fields);
 list.append(label('summary','buildList'),toolbar,scroll);
 titles.append(element('th'));
 const widths=[['selection',null,48]];
 const controls={};let visible=[];
 for(const [key,labelKey,type,width] of columns){
  const th=element('th');
  th.append(localized(element('span'),()=>({modelName:tr('名称','Name'),build:tr('版本','Version'),type:tr('类型','Type'),module:tr('框架','Framework'),stage:tr('阶段','Stage'),initial_training:tr('开始','Started')})[labelKey]||t(labelKey)));
  titles.append(th);widths.push([key,th,width]);
  if(type==='config'||type==='size')continue;
  const cell=element('div');cell.append(label('span',labelKey));fields.append(cell);
  if(type==='multi'){
   const disclosure=element('div');disclosure.className='column-dropdown';const selectionLabel=()=>managementFilters[key]?.length?managementFilters[key].length+' '+tr('项','selected'):t('any');
   const dropdown=button(selectionLabel,()=>{const open=menu.hidden;for(const node of root.querySelectorAll('.column-menu'))node.hidden=true;menu.hidden=!open;});const menu=element('div');menu.className='column-menu';menu.hidden=true;disclosure.append(dropdown,menu);
   const choices=[...new Set(records.map(row=>row[key]||'unknown'))].sort();
   controls[key]=[];
   for(const value of choices){
    const input=element('input');input.type='checkbox';input.value=value;
    input.checked=(managementFilters[key]||[]).includes(value);
    input.onchange=()=>{managementFilters[key]=controls[key].filter(el=>el.checked).map(el=>el.value);dropdown.textContent=selectionLabel();draw();};
    const wrapper=element('label');
    wrapper.append(input,literal('span',value));
    menu.append(wrapper);controls[key].push(input);
   }
   cell.append(disclosure);
  }else{
   const input=element('input');input.type='text';input.value=managementFilters[key]||'';
   if(type==='number'){input.type='number';input.min='0';input.step='1';}
   localized(input,()=>t(labelKey),'aria-label');
   if(type==='date')input.placeholder='yyyymmdd-yyyymmdd';
   input.oninput=()=>{managementFilters[key]=input.value;draw();};cell.append(input);controls[key]=input;
  }
 }
 const serverTitle=element('th',tr('服务器原件','Server original')), goTitle=element('th',t('goTo'));
 titles.append(serverTitle,goTitle);
 managementColumnWidths(table,[...widths,['server',serverTitle,166],['preview',goTitle,62]]);
 const fieldText=value=>Array.isArray(value)?value.join(', '):value;
 function matches(row){
  for(const [key,,type] of columns){
   const value=managementFilters[key];if(!value?.length)continue;
   if(type==='multi'){
    if(!value.includes(row[key]||'unknown'))return false;
   }else if(type==='date'){
    const match=value.match(/^(\d{8})?-(\d{8})?$/);
    const valid=part=>!part||(()=>{const date=new Date(part.slice(0,4)+'-'+part.slice(4,6)+'-'+part.slice(6,8)+'T00:00:00Z');return Number.isFinite(+date)&&date.toISOString().slice(0,10).replaceAll('-','')===part;})();
    const error=!match||!valid(match[1])||!valid(match[2])||match[1]&&match[2]&&match[1]>match[2];
    controls[key].setCustomValidity(error?t('invalidDate'):'');controls[key].title=error?t('invalidDate'):'';
    if(error)return false;
    const day=row.started?new Date(row.started).toLocaleDateString('sv-SE').replaceAll('-',''):'';
    if(!day||match[1]&&day<match[1]||match[2]&&day>match[2])return false;
   }else if(type==='number'){
    if(row[key]!==Number(value))return false;
   }else if(type==='text'&&!matchesText([fieldText(row[key]),key==='name'?row.source_name:key==='host'?row.host_display:''],value.toLowerCase()))return false;
  }return true;
 }
 function draw(){
  body.replaceChildren();visible=records.filter(matches);
  for(const model of visible){
   const row=body.insertRow(),checkbox=element('input');checkbox.type='checkbox';checkbox.checked=managementChecked.has(model.id);
   checkbox.onchange=()=>{if(checkbox.checked)managementChecked.add(model.id);else managementChecked.delete(model.id);savePage();updateCount();};
   row.insertCell().append(checkbox);
   for(const [key,,type] of columns){
    const cell=row.insertCell();
    if(type==='config'){
     if(model.has_model_config)cell.append(button(tr('查看','View'),()=>showModelConfig(model)));
     else cell.textContent='—';
     continue;
    }
    if(type==='size'){cell.textContent=sizeText(model[key]);continue;}
    if(key==='started'){
     const date=()=>model.started?formatDate(model.started):t('unknown');
     localized(cell,date);localized(cell,date,'title');
    }
    else{
     const raw=key==='name'?model.short_name:key==='build'?model.build.replace(/^build/,''):
      key==='host'?(model.host_display||model.host):model[key];
     const value=fieldText(raw);
     cell.translate=false;
     cell.textContent=value===0?'0':value||'—';
     cell.title=String((key==='name'?model.name:key==='build'?model.build:value)??'');
    }
   }
   const server=row.insertCell();
   server.className='management-server-actions';
   if(model.external){
    if(model.scheduled)server.append(element('span',tr('训练清单引用','In worklist')));
    if(model.downstream?.length)server.append(element('span',tr('下游','Downstream')+' · '+model.downstream.join(', ')));
    if(model.retired_at)server.append(element('span',tr('可删除时间','Delete after')+' '+formatDate(Date.parse(model.retired_at)+7*86400000)));
    else server.append(element('span',model.server_archived===true?tr('已归档','Archived'):
     model.server_archived===false?tr('活动','Active'):tr('待服务器确认','Unverified')));
    if(model.last_ticket){
     const ticket=model.last_ticket;
     const caption=ticket.status==='rejected'?tr('上次操作被拒绝','Last operation rejected'):tr(...ticketStates[ticket.status]);
     const ticketControl=button(caption,()=>openModelTicket(ticket));ticketControl.title=caption;
     server.append(' ',ticketControl);
    }
    if(ticketHost===model.host&&model.fingerprint&&!model.preview_only){
     const menu=element('details');menu.append(element('summary',tr('服务器操作','Server actions')));
     for(const operation of Object.keys(serverActions)){
      if(!canRequest(model,operation))continue;
      const action=button(tr(...serverActions[operation]),()=>createModelTicket([model],operation));
      if(danger(operation))action.className='ticket-danger';
      action.title=action.textContent;menu.append(action);
     }
     server.append(menu);
    }
   }else server.textContent='—';
   const go=element('a','↗');localized(go,()=>t('goTo'),'title');localized(go,()=>t('goTo'),'aria-label');go.href='/preview?'+new URLSearchParams({model:model.model_id,build:model.build,hidden:'1',archived:model.archived?'1':'0'});
   go.onclick=event=>{
    event.preventDefault();options.goTo(new URL(go.href).search);
   };
   row.insertCell().append(go);
  }updateCount();
 }
 const summary=()=>tr('已选 ','Selected ')+managementChecked.size+' · '+visible.length+'/'+records.length;
 localized(countLabel,summary);
 const bulk=[];
 const selected=()=>records.filter(model=>managementChecked.has(model.id));
 function updateCount(){
  countLabel.textContent=summary();
  const rows=selected();
  for(const [control,op] of bulk){
   control.disabled=!rows.length||rows.length!==managementChecked.size||!rows.every(row=>row.external&&row.host===ticketHost&&
    row.fingerprint&&!row.preview_only&&canRequest(row,op));
  }
 }
 for(const operation of ['hide','show']){
  toolbar.append(action(operation,async()=>{
   const items=selected().map(row=>({id:row.id}));
   if(!items.length)return;
   const result=await (await api('/api/action',{action:'apply_models',operation,items})).json();
   managementChecked.clear();await refreshManagement(true);
   if(result.some(item=>!item.ok))setNotice(result.filter(item=>!item.ok).map(item=>item.error).join('\n'));
  }));
 }
 if(ticketHost)for(const op of ['pause','enable','archive','retire']){
  const control=button(tr(...serverActions[op]),()=>createModelTicket(selected(),op));
  if(danger(op))control.className='ticket-danger';
  toolbar.append(control);bulk.push([control,op]);
 }
 const toggleColumns=button(expanded?tr('收起扩展列','Hide extra columns'):tr('展开更多列','Show more columns'),async()=>{
  managementExpanded=!expanded;
  localStorage.setItem(managementColumnsKey,managementExpanded?'1':'0');
  toggleColumns.disabled=true;
  try{await refreshManagement(true);}finally{toggleColumns.disabled=false;}
 });
 toggleColumns.setAttribute('aria-expanded',String(expanded));
 toolbar.prepend(toggleColumns);
 toolbar.append(action('selectVisible',()=>{for(const row of visible)managementChecked.add(row.id);draw();}),
  action('invert',()=>{for(const row of visible){if(managementChecked.has(row.id))managementChecked.delete(row.id);else managementChecked.add(row.id);}draw();}),
  action('clear',()=>{managementChecked.clear();draw();}),action('operationHistory',showHistory),
  button(tr('服务器工单','Server tickets'),()=>modelTicketHistory(tickets)),countLabel);
 if(!ticketHost&&records.some(model=>model.external)){
  toolbar.append(element('small',tr('服务器工单尚未配对','Server ticket pairing is not configured')));
 }

 const rejected=records.filter(model=>model.last_ticket?.status==='rejected');
 const alerts=element('div');alerts.setAttribute('role','alert');
 for(const warning of warnings){
  const details=element('details');
  details.append(localized(element('summary'),()=>tr(...warning.title)+' · '+tr(...warning.source)));
  for(const field of warning.fields||[]){
   details.append(localized(element('p'),()=>tr(...field.label)+' '+field.value));
  }
  alerts.append(details);
 }
 for(const model of rejected){
  alerts.append(button(tr('服务器拒绝工单','Server ticket rejected')+' · '+model.name+' · '+model.build,
   ()=>openModelTicket(model.last_ticket)));
 }
 const scrollLeft=pane.querySelector('.management-table')?.scrollLeft??0;
 pane.replaceChildren(alerts,filterSection,list);draw();scroll.scrollLeft=scrollLeft;
}
function setup(){
 localized($('filter-title'),()=>modelPage?tr('模型属性、产物与日期','Model properties, artifacts and dates'):tr('邮件来源、类型与状态','Mail source, type and status'));
 localized($('search'),()=>t('search'),'placeholder');
 localized($('search'),()=>t('search'),'aria-label');
 for(const id of ['host','status','view'])localized($(id),()=>t(id),'aria-label');
 $('view').append(...(modelPage?['active','archived']:['active','archived','trash']).map(value=>option(value)));
 setOptions('host',[],'allHosts');setOptions('status',[],'allStatus');
 localized($('count'),()=>t('loading'));
 if(!comparison)localized($('detail'),()=>t(modelPage?'selectModel':'selectMail'));
 $('status').hidden=modelPage;
 if(!modelPage&&!guest){
  const navigation=action(managing?'backMail':'manageMail',toggleManagement);
  root.prepend(navigation);
 }
 if(modelPage){
  setupModelLayout();
  const bar=$('model-filters');bar.hidden=false;
  for(const id of Object.keys(modelFields))bar.append(field(id,id));
  const experiment=field('experiment','experiment');
  experiment.append(option('','allExperiments'),option('TensorBoard'),option('Optuna'),
                    option('yes','hasExperiment'),option('no','noExperiment'));
  const date=field('dateField','dateField');
  date.append(...['initial_training','last_train','last_test'].map(value=>option(value)));
  bar.append(experiment,date);
  for(const id of ['from','to']){
   const input=field(id,id,'input');input.type='date';
   const wrapper=element('label');wrapper.append(label('span',id),' ',input);bar.append(wrapper);
  }
  const unknown=field('dateUnknown','dateUnknown','input');unknown.type='checkbox';
  const wrapper=element('label');wrapper.append(unknown,label('span','dateUnknown'));bar.append(wrapper);
  bar.append(action('clearFilters',()=>{
   for(const id of ['search','host',...Object.keys(modelFields),'experiment','from','to'])$(id).value='';
   if(comparison)$('short').value='no';
   $('dateField').value='initial_training';$('dateUnknown').checked=false;render();
  }));
 }else{
  const preference='learndl-mail-archive-';
  const sort=sortControl('mail-sort',preference,mailSortOptions,'newest');
  if(managing){
   setupMailManagement(sort);
  }else{
   root.querySelector('.layout').classList.add('mail-layout');
   setupSidebar(preference,350);
   $('list-header').after(sort);
  }
  const type=field('mail-type','mailType');
  type.append(option('','allMailTypes'));
  $('status').before(type);
  const flagged=element('input');
  flagged.id='flagged-only';flagged.type='checkbox';
  const flaggedLabel=element('label');
  flaggedLabel.className='mail-filter-check';
  flaggedLabel.append(flagged,label('span','flaggedOnly'));
  const toolbar=$('status').closest('.toolbar');
  toolbar.append(flaggedLabel);
  const exclusions=element('fieldset'), checks=element('div');
  exclusions.id='mail-status-filters';checks.className='toolbar';
  for(const [value,key] of [
   ['manual','manualHide'],['taskStarted','taskStarted'],['gitUpdated','gitUpdated'],
   ['skipped','skippedFilter'],['outbound','outbound'],['waiting','waitingFilter'],
  ]){
   const check=element('input'), wrapper=element('label');
   check.type='checkbox';check.value=value;check.checked=true;
   wrapper.className='mail-filter-check';
   wrapper.append(check,label('span',key));
   checks.append(wrapper);
  }
  exclusions.append(label('legend','hideMail'),checks);
  toolbar.after(exclusions);
 }
 const ids=['search','host','status','view','mail-type','flagged-only','mail-status-filters',...Object.keys(modelFields),'experiment','dateField','from','to','dateUnknown'];
 for(const id of ids)if($(id))$(id).oninput=()=>{mailPage=0;selectedMail.clear();render();};
 if(filters.has('run'))setNotice(()=>t('runFilter'));
 updateLanguage();
}
function updateLanguage(){
 for(const e of root.querySelectorAll('[data-localized]'))for(const update of bindings.get(e)||[])update();
 if(!modelPage&&$('mail-sort').value==='subject')render();
}
let refreshing=false;
async function refresh(){
 if(refreshing||pendingMailAnnotations.size)return;
 const revision=mailAnnotationRevision;
 refreshing=true;
 try{
  const data=await (await api(url(modelPage?'/api/models':'/api/list',{run:filters.get('run')||''}))).json();
  if(revision!==mailAnnotationRevision)return;
  rows=modelPage?data.files:data;models=modelPage?data.models:{};
  setOptions('host',modelPage?Object.values(models).map(model=>model.host):rows.map(r=>r.host),'allHosts');
  if(modelPage){
   const builds=Object.values(models).flatMap(model=>model.builds);
   for(const [id,key] of Object.entries(modelFields))setOptions(id,builds.map(build=>modelValue(build,key)).concat(id==='short'&&comparison?['no','yes']:[]),filterLabels[id]);
   if(comparison&&!loaded)$('short').value='no';
  }else{
   const types=rows.map(r=>r.mail_type||'other');
   if(rows.some(r=>r.outbound))types.push('outbound');
   setOptions('mail-type',types,'allMailTypes',{labels:true});
   setOptions('status',rows.map(mailStatus),'allStatus',{labels:true});
  }
  if(!loaded)restoreControls();
  const firstLoad=!loaded;
  loaded=true;setNotice(filters.has('run')?()=>t('runFilter'):'');
  if(firstLoad&&options.mail&&filters.has('file')){
   const row=rows.find(item=>item.id===active);
   if(row)$('view').value=row.trashed?'trash':row.archived?'archived':'active';
  }
  render({advance:active,restore:firstLoad&&!modelPage?active:undefined});
  if(firstLoad&&options.mail&&filters.has('file')&&!managing&&active&&!root.querySelector('.mail-heading')){
   const row=rows.find(item=>item.id===active);
   if(row)showMailSelection(row);
  }
 }catch(error){
  if(!loaded){bindings.delete($('count'));localized($('count'),()=>t('loadFailed'));}
  setNotice(()=>t('catalogError')+' · '+error.message);
 }finally{
  refreshing=false;
 }
}
function modelValue(m,key){
 return key==='short_test'&&m[key]!=null?(m[key]?'yes':'no'):m[key]??'unknown';
}
function visibleState(r){
 const state=$('view').value;
 return state==='trash'?r.trashed:!r.trashed&&Boolean(r.archived)===(state==='archived');
}
const matchesText=(values,query)=>values.filter(Boolean).join(' ').toLowerCase().includes(query);
function modelDate(model,field){
 if(field==='created_at')return model.created_at;
 if(field==='last_train')return model.last_train?.finished_at;
 if(field==='last_test')return model.properties?.last_test?.finished_at;
 return model.properties?.initial_training?.started_at;
}
function modelSortTime(build,order){
 const time=Date.parse(modelDate(build,order));
 return Number.isFinite(time)?time:-Infinity;
}
function modelMatches(model){
 if($('host').value&&model.host!==$('host').value)return false;
 for(const [id,key] of Object.entries(modelFields))if($(id).value&&$(id).value!==modelValue(model,key))return false;
 const exp=$('experiment').value;
 if(exp&&(exp==='yes'?!model.experiments.length:exp==='no'?model.experiments.length:
          !model.experiments.includes(exp.toLowerCase())))return false;
 const from=$('from').value, to=$('to').value, field=$('dateField').value;
 if(!from&&!to&&!$('dateUnknown').checked)return true;
 const value=modelDate(model,field);
 if($('dateUnknown').checked)return !value;
 if(!value)return false;
 const date=new Date(value);
 const day=[date.getFullYear(),date.getMonth()+1,date.getDate()].map(n=>String(n).padStart(2,'0')).join('-');
 return (!from||day>=from)&&(!to||day<=to);
}
function render({advance,restore}={}){
 if(!loaded)return;
 const query=$('search').value.trim().toLowerCase();
 if(modelPage){renderModels(rows.filter(r=>!r.trashed),query);return;}
 const status=$('status').value, type=$('mail-type').value;
 const hidden=new Set([...$('mail-status-filters').querySelectorAll(':checked')].map(check=>check.value));
 const flaggedOnly=$('flagged-only').checked;
 const matches=rows.filter(visibleState).filter(r=>(!$('host').value||r.host===$('host').value)&&
  (!r.hidden||!hidden.has('manual'))&&(!flaggedOnly||r.flagged)&&
  (status?mailStatus(r)===status:!hidden.has(mailStatus(r)))&&
  (type==='outbound'?r.outbound:!type||(r.mail_type||'other')===type)&&
  (type==='outbound'||!r.outbound||!hidden.has('outbound'))&&
  matchesText([r.label,r.host,r.metadata?.task,r.metadata?.script,r.stamp],query));
 const order=$('mail-sort').value;
 // The listing already orders original message times newest first.
 if(order==='oldest')matches.sort((a,b)=>mailSortTime(a)-mailSortTime(b));
 if(order==='subject'){
  const collator=new Intl.Collator(lang==='en'?'en-US':'zh-CN',{sensitivity:'base'});
  matches.sort((a,b)=>collator.compare(mailSubject(a),mailSubject(b)));
 }
 const previousIndex=advance===active?mailMatches.findIndex(row=>row.id===active):-1;
 const restoredIndex=matches.findIndex(row=>row.id===restore);
 let nextIndex=restoredIndex;
 const advanceSelection=previousIndex>=0&&!matches.some(row=>row.id===active);
 if(advanceSelection)nextIndex=Math.min(previousIndex,matches.length-1);
 if(nextIndex>=0)mailPage=Math.floor(nextIndex/MAIL_PAGE_SIZE);
 mailMatches=matches;
 const pages=Math.max(1,Math.ceil(matches.length/MAIL_PAGE_SIZE));
 mailPage=Math.min(mailPage,pages-1);
 const pageRows=matches.slice(mailPage*MAIL_PAGE_SIZE,(mailPage+1)*MAIL_PAGE_SIZE);
 const pager=$('mail-pages');
 pager.hidden=pages===1;
 const move=step=>()=>{mailPage+=step;selectedMail.clear();render();$('items').scrollTop=0;};
 const previous=action('previous',move(-1)),next=action('next',move(1));
 previous.disabled=mailPage===0;next.disabled=mailPage+1===pages;
 pager.replaceChildren(previous,element('small',`${mailPage+1} / ${pages}`),next);
 if(managing){
  renderMailManagement(pageRows);
 }else{
  $('items').replaceChildren(...pageRows.map(fileRow));
  if(!pageRows.length)$('items').append(label('p','noMail'));
  if(nextIndex>=0||advanceSelection)showMailSelection(matches[nextIndex]);
  else if(active){
   const current=rows.find(row=>row.id===active);
   if(current)for(const control of $('detail').querySelectorAll('[data-mail-field]')){
    updateMailAnnotationButton(control,current);
   }
  }
 }
 bindings.delete($('count'));
 localized($('count'),()=>items(matches.length));
}
function mailSortTime(row){
 const time=Date.parse(row.stamp);
 return Number.isFinite(time)?time:Infinity;
}
function mailSubjectWithoutPlatform(row){
 return row.label.replace(/^Learndl\s*\[[^\]]+\]\s*[:：]\s*/i,'');
}
function mailSubject(row){
 const subject=mailSubjectWithoutPlatform(row);
 return subject.replace(/^(?:success|succeeded|completed?|fail(?:ed|ure)?|error|killed|timeout|aborted|cancelled|skipped|running|pending)\s+[-–—]\s+/i,'')||subject||row.label;
}
function mailStatusKey(value){
 const status=value?.trim().toLowerCase().replace(/[\s_-]+/g,' ')||'';
 if(/^(success|succeeded|complete|completed)$/.test(status))return 'success';
 if(/^(fail|failed|failure|error|killed|timeout|timed out|aborted|interrupted)$/.test(status))return 'failed';
 if(/^(skipped|skip)$/.test(status))return 'skipped';
 if(/^(cancelled|canceled)$/.test(status))return 'cancelled';
 if(status==='started')return 'taskStarted';
 if(status==='git updated')return 'gitUpdated';
 if(['running','waiting','pending','paused','alert'].includes(status))return status;
 return '';
}
function mailStatus(row){
 if(row.activity_status)return mailStatusKey(row.activity_status)||'unknown';
 const [subject,phase,event]=mailSubjectWithoutPlatform(row).toLowerCase().split(/\s+[-–—]\s+/);
 const raw=row.metadata?.status?.trim(), status=mailStatusKey(raw);
 // Older Watchdog notifications have no structured event status.
 if(subject==='watchdog git updated')return 'gitUpdated';
 if(['watchdog alert','watchdog git update blocked'].includes(subject))return 'alert';
 if(subject==='watchdog git update paused')return 'paused';
 if(subject==='maintenance admission delayed')return 'waiting';
 if(subject==='watchdog idle worklist')return mailStatusKey(event)||status||'unknown';
 if(subject==='watchdog installation'){
  if(phase==='check or retiming failed'||phase==='repair_required')return 'failed';
  return mailStatusKey(phase)||status||'unknown';
 }
 if(subject==='learndl version patch failed')return 'failed';
 if(subject==='learndl version patches completed')return 'success';
 return status||(phase&&mailStatusKey(subject))||
  (raw&&raw.toLowerCase()!=='unknown'?raw:'unknown');
}
function mailStatusMark(status){
 if(mutedMailStatuses.includes(status))return ['●','muted'];
 if(status==='success')return ['●','success'];
 if(status==='failed'||status==='alert')return ['◆','failed'];
 if(status==='running')return ['◐','running'];
 if(['waiting','pending','paused'].includes(status))return ['○','running'];
 return ['○','unknown'];
}
function outboundTag(){
 const tag=label('span','outbound');
 tag.className='mail-outbound-tag';
 return tag;
}
const mailAnnotationIcons={
 hidden:'<path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6-10-6-10-6Z"/><circle cx="12" cy="12" r="2.5"/><line x1="3" y1="3" x2="21" y2="21"/>',
 flagged:'<path d="m12 3 2.8 5.7 6.2.9-4.5 4.4 1.1 6.2-5.6-3-5.6 3 1.1-6.2L3 9.6l6.2-.9Z"/>',
};
function mailAnnotationButton(row,field,iconOnly){
 const key=field==='hidden'?'hideMail':'flagMail';
 const undo=field==='hidden'?'unhideMail':'unflagMail';
 const control=button(iconOnly?'':()=>t(key),()=>changeMailAnnotation(row.id,field,control));
 control.className='mail-annotation';
 control.dataset.mailId=row.id;
 control.dataset.mailField=field;
 localized(control,()=>t(key),'aria-label');
 localized(control,()=>t(control.getAttribute('aria-pressed')==='true'?undo:key),'title');
 if(iconOnly)control.innerHTML='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'+mailAnnotationIcons[field]+'</svg>';
 updateMailAnnotationButton(control,row);
 return control;
}
function updateMailAnnotationButton(control,row){
 control.setAttribute('aria-pressed',String(Boolean(row[control.dataset.mailField])));
 control.setAttribute('aria-disabled',String(pendingMailAnnotations.has(row.id)));
 for(const update of bindings.get(control))update();
}
function mailAnnotationControls(id){
 return [...root.querySelectorAll('[data-mail-id="'+CSS.escape(id)+'"]')];
}
async function changeMailAnnotation(id,field,control){
 const row=rows.find(mail=>mail.id===id);
 if(!row||pendingMailAnnotations.has(id))return;
 const before=Boolean(row[field]), previousActive=active;
 const keepFocus=document.activeElement===control;
 const fromDetail=$('detail').contains(control);
 const focusControl=()=>{
  if(!keepFocus)return;
  const area=$(fromDetail?'detail':'items');
  const match=mailAnnotationControls(id).find(node=>area.contains(node)&&node.dataset.mailField===field);
  const next=area.querySelector(fromDetail?'[data-mail-field="'+field+'"]':'.item[aria-current=true]')||
   area.querySelector('.item');
  (match||next||$('sidebar-toggle')).focus({preventScroll:true});
 };
 pendingMailAnnotations.add(id);
 mailAnnotationRevision++;
 row[field]=!before;
 render({advance:id});
 focusControl();
 const nextActive=active;
 try{
  await api('/api/action',{action:'set_mail_annotation',id,field,value:row[field]});
 }catch(error){
  row[field]=before;
  const restore=previousActive===id&&nextActive!==id&&active===nextActive?id:undefined;
  render({restore});
  if(keepFocus&&!document.activeElement?.closest('[data-mail-id], [data-file]'))focusControl();
  throw error;
 }finally{
  pendingMailAnnotations.delete(id);
  for(const node of mailAnnotationControls(id))updateMailAnnotationButton(node,row);
 }
}
function fileRow(r){
 const shortTitle=mailSubject(r), b=button('',()=>details(r));
 b.className='item';b.dataset.file=r.id;b.setAttribute('aria-current',String(active===r.id));b.title=shortTitle;
 const title=element('span');title.className='mail-item-title';
 const status=mailStatus(r), [symbol,tone]=mailStatusMark(status);
 const mark=element('span',symbol);
 mark.className='mail-status';mark.dataset.state=status;mark.dataset.tone=tone;mark.setAttribute('role','img');
 localized(mark,()=>t(status),'aria-label');
 localized(mark,()=>t(status),'title');
 title.append(mark,element('span',shortTitle));
 if(r.outbound)title.append(outboundTag());
 b.append(title,localized(element('small'),()=>
  [r.host,r.stamp&&formatDate(r.stamp)].filter(Boolean).join(' · ')));
 const card=element('div'), controls=element('div');
 card.className='mail-card';controls.className='mail-card-actions';
 controls.append(mailAnnotationButton(r,'hidden',true),mailAnnotationButton(r,'flagged',true));
 card.append(b,controls);
 return card;
}
function folder(actionName,id,build){
 return async()=>{
  const locally=confirm(t('confirmFolder'));
  const data=await (await api('/api/action',{action:actionName,id,build,open_locally:locally})).json();
  setNotice(data.folder);
 };
}
function properties(model){
 const fields=element('dl');fields.className='properties';
 const add=(key,fn)=>fields.append(label('dt',key),localized(element('dd'),fn));
 for(const [id,key] of Object.entries(modelFields))fields.append(label('dt',id),literal('dd',modelValue(model,key)));
 const time=(record,key)=>record?.[key]?formatDate(record[key])+
  (record.status==='estimated'?' · '+t('estimated'):''):t('unknown');
 const props=model.properties||{};
 add('initial_training',()=>time(props.initial_training,'started_at'));
 add('last_train',()=>time(model.last_train,'finished_at'));
 add('last_test',()=>time(props.last_test,'finished_at'));
 const details=element('div');
 for(const key of ['initial_training','resume_training','last_test']){
  const record=props[key];
  const node=element('details'), values=element('dl');values.className='properties';
  node.dataset.section=key;
  const summary=label('summary',key==='last_test'?'lastTestInfo':key);
  if(!record){node.append(summary,label('p','noRecord'));details.append(node);continue;}
  const field=(key,fn)=>values.append(label('dt',key),localized(element('dd'),fn));
  field('started',()=>time(record,'started_at'));field('finished',()=>time(record,'finished_at'));
  field('propertyStatus',()=>t(record.status||'unknown'));
  field('coverage',()=>record.date_range?.join(' – ')||t('unknown'));
  if(record.count!=null){
   field('resumes',()=>String(record.count));
   field('firstResume',()=>time(record,'first_started_at'));
   field('cumulative',()=>record.cumulative_date_range?.join(' – ')||t('unknown'));
  }
  field('Git HEAD',()=>record.git_head||t('unknown'));
  if(record.source)field('provenance',()=>t(record.source)+(record.finish_source?' · '+t(record.finish_source):''));
  if(record.run_id)field('runId',()=>record.run_id);
  node.append(summary,values);details.append(node);
 }
 return [fields,details];
}
function renderModels(records,query){
 const order=$('model-sort').value;
 const newestFirst=(a,b)=>(modelSortTime(b,order)-modelSortTime(a,order))||0;
 const groups=new Map();
 for(const row of records){
  const key=row.model_id;
  if(!key)continue;
  if(!groups.has(key))groups.set(key,[]);
  groups.get(key).push(row);
 }
 for(const key of Object.keys(models))if(!groups.has(key))groups.set(key,[]);
 const modelEntries=new Map();
 for(const [key,files] of groups){
  const model=models[key]||{host:files[0].host,name:files[0].model,experiments:[]};
  const all=[...(model.builds||[])];
  for(const build of new Set(files.map(row=>row.build||''))){
   if(!all.some(entry=>entry.build===build))all.push({...model,build,versions:[]});
  }
  const builds=all.filter(build=>{
   const candidates=files.filter(r=>(r.build||'')===build.build);
   return (!build.hidden||filters.get('hidden')==='1'&&build.build===activeBuild)&&Boolean(build.physically_archived)===($('view').value==='archived')&&modelMatches(build)&&
    matchesText([build.name,build.source_name,model.host,build.build,build.stage,build.module,
      ...candidates.flatMap(r=>r.html_log?[r.relative,modelFileLabel(r)]:[r.relative])],query);
  });
  if(!builds.length)continue;
  if(order!=='original')builds.sort(newestFirst);
  modelEntries.set(key,{model,builds,total:all.length});
 }
 const orderedEntries=[...modelEntries];
 if(order!=='original')orderedEntries.sort(([,a],[,b])=>newestFirst(a.builds[0],b.builds[0]));
 if(!modelEntries.has(activeModel)){
  activeModel=orderedEntries[0]?.[0]||'';activeBuild=null;active='';version='';
 }
 const current=modelEntries.get(activeModel);
 if(current&&!current.builds.some(b=>b.build===activeBuild)){
  activeBuild=current.builds[0].build;active='';version='';
 }
 const entries=orderedEntries.map(([key,{model,builds,total}])=>{
  const item=element('div');
  const b=button('',()=>{
   if(activeModel!==key){activeModel=key;activeBuild=null;active='';version='';render();}
  });
  const metadata=element('small'),source=element('span',model.host);
  if(model.host==='mengkjin-server')source.className='server-source';
  metadata.append(source,' · ',localized(element('span'),()=>count(total,['个版本','build','builds'])));
  b.replaceChildren(element('span',builds.find(b=>key===activeModel&&b.build===activeBuild)?.name||builds[0].name),metadata);
  function addControl(row, build){
   const add=button('＋',()=>comparison.add(key,build));
   add.className='compare-add';
   localized(add,()=>tr('加入对比','Add to comparison')+' · '+build.name+' · '+build.build,'aria-label');
   add.title=add.getAttribute('aria-label');
   row.classList.add('compare-model-row');
   row.draggable=true;
   row.ondragstart=event=>event.dataTransfer.setData('application/x-learndl-build',
    JSON.stringify({id:key,build:build.build,name:build.name,host:build.host}));
   row.append(add);
  }
  b.className='item';b.setAttribute('aria-current',String(key===activeModel));item.append(b);
  if(comparison&&builds.length===1)addControl(item,builds[0]);
  if(key===activeModel&&builds.length>1){
   const list=element('div');list.className='model-builds';
   for(const build of builds){
    const choose=button(()=>[build.name!==model.name?build.name:'',build.build||t('history')].filter(Boolean).join(' · '),()=>{
     activeBuild=build.build;active='';version='';render();
    });
    choose.className='item';choose.setAttribute('aria-current',String(build.build===activeBuild));if(comparison){
     const row=element('div');row.append(choose);addControl(row,build);list.append(row);
    }else list.append(choose);
   }
   item.append(list);
  }
  return item;
 });
 $('items').replaceChildren(...entries);
 bindings.delete($('count'));localized($('count'),()=>count(modelEntries.size,['个模型','model','models']));
 if(comparison)return;
 const pane=$('detail'), preview=$('model-file-detail');bindings.delete(pane);
 preview.hidden=!current;
 if(!current){
  resetModelPreview();
  localized(pane,()=>t('noModel'));return;
 }
 const m=current.builds.find(build=>build.build===activeBuild);
 const versions=m.versions||[];
 if(!versions.some(v=>v.batch===version))version=versions[0]?.batch??'';
 const snapshot=versions.find(v=>v.batch===version);
 const members=new Set(snapshot?.files||[]);
 const filesForModel=(groups.get(activeModel)||[]).filter(r=>(r.build||'')===activeBuild);
 const unique=new Map();
 for(const row of filesForModel){
  if(!m.build&&row.relative?.match(/^(configs|logs)\//)&&versions.length&&!members.has(row.id))continue;
  const path=row.relative||row.label;
  if(!unique.has(path))unique.set(path,row);
 }
 shown=[...unique.values()];
 if(preview.hidden||!shown.some(r=>r.id===active))resetModelPreview();
 const identity=JSON.stringify([activeModel,activeBuild]);
 const previous=pane.dataset.build===identity
  ?new Map([...pane.querySelectorAll('details[data-section]')].map(node=>[node.dataset.section,node.open]))
  :new Map();
 pane.dataset.build=identity;
 const files=element('div'), actions=element('div');
 actions.className='actions model-actions';files.className='model-files';
 const heading=element('div');heading.className='row model-heading';
 heading.append(element('h2',m.name));
 const caption=localized(element('small'),()=>[m.host,m.build||t('history'),
  m.server_archived===true?tr('服务器已归档','Archived on server'):
   m.server_archived===false?tr('服务器当前可用','Active on server'):''].filter(Boolean).join(' · '));
 const picker=element('div');
 if(!m.build&&versions.some(v=>v.batch)){
  const select=field('metadata-version','history');
  select.append(...versions.map((v,i)=>localized(new Option('',v.batch),()=>
   [i===0?t('latest'):'',v.batch?batchDate(v.batch):'',v.historical?t('backfill'):''].filter(Boolean).join(' · '))));
  select.value=version;select.onchange=()=>{version=select.value;render();};
  const lab=element('label');lab.append(label('span','history'),' ',select);picker.append(lab);
  if(snapshot?.missing)picker.append(label('small','incomplete'));
 }
 const sectionOf=r=>r.type==='tensorboard'?'TensorBoard':r.type==='optuna'?'Optuna':
  r.relative?.startsWith('metadata/')?'metadata':r.relative?.startsWith('configs/')?'configurations':
  /^(logs|run_logs|html)\//.test(r.relative||'')||r.type==='process_log'?'logs':'results';
 for(const key of ['configurations','metadata','logs','results','TensorBoard','Optuna']){
  const items=shown.filter(r=>sectionOf(r)===key);
  if(!items.length)continue;
  if(key==='logs')items.sort((a,b)=>{
   if(!a.html_log||!b.html_log)return Number(Boolean(a.html_log))-Number(Boolean(b.html_log));
   return (Date.parse(b.html_log.started_at)||0)-(Date.parse(a.html_log.started_at)||0);
  });
  const section=element('details');section.dataset.section=key;
  section.append(localized(element('summary'),()=>t(key)+' · '+items.length),...items.map(modelFileRow));files.append(section);
 }
 const info=element('details');info.className='model-section';info.dataset.section='modelInfo';
 info.append(label('summary','modelInfo'),...properties(m));
 const fileSection=element('details');fileSection.className='model-section';fileSection.dataset.section='modelFiles';
 fileSection.append(label('summary','modelFiles'),picker,files);
 pane.replaceChildren(heading,caption,actions,info,fileSection);
 const sections=[...pane.querySelectorAll('details[data-section]')];
 for(const section of sections) section.open=previous.get(section.dataset.section)??(section===fileSection);
 const toggle=button('',()=>{
  const open=!sections.every(section=>section.open);
  for(const section of sections)section.open=open;
  updateToggle();
 });
 const updateToggle=()=>{toggle.textContent=t(sections.every(section=>section.open)?'collapseDetails':'expandDetails');};
 localized(toggle,()=>t(sections.every(section=>section.open)?'collapseDetails':'expandDetails'));
 for(const section of sections)section.ontoggle=updateToggle;
 actions.append(toggle);
 actions.append(desktopAction('modelFolder',folder('model_folder',activeModel,activeBuild)));
 if(guest)actions.append(label('small','desktopOnly'));
 if(!guest)actions.append(action('hide',async()=>{
  const data=await (await api('/api/model-management')).json();
  const entry=data.records.find(row=>row.model_id===(m.id||activeModel)&&row.build===m.build);
  await confirmOperation('hide',[{id:entry.id}]);
 }));
}
function resetModelPreview(){
 previewRequest?.abort();
 active='';
 if(blobURL){URL.revokeObjectURL(blobURL);blobURL='';}
 $('model-file-detail').replaceChildren(label('h2','filePreview'),label('p','selectFile'));
}
function modelFileLabel(r){
 const log=r.html_log;
 if(!log)return r.label;
 if(!log.started_at)return log.title||t('htmlRun');
 const phases=[];
 if(log.training)phases.push(t(log.resume?'htmlResumeTraining':'htmlTraining'));
 if(log.testing)phases.push(t('htmlTesting'));
 const segment=log.segment?tr('第 '+log.segment+' 段','Segment '+log.segment):'';
 return [segment,phases.join(' + ')].filter(Boolean).join(' · ');
}
function modelFileRow(r){
 const line=element('div');
 if(['tensorboard','optuna'].includes(r.type)){
  line.className='experiment-row';
  const actions=element('div');
  actions.className='actions';
  const title=r.model||r.label;
  const start=action('startOrOpen',()=>options.openExperiment(r.type,r.id,title));
  actions.append(start);
  line.append(element('span',r.label),actions);return line;
 }
 const b=button(()=>modelFileLabel(r),()=>modelFileDetails(r));
 b.className='item';b.dataset.file=r.id;b.setAttribute('aria-current',String(active===r.id));
 if(r.html_log){
  const log=r.html_log;
  b.title=r.relative||r.label;
  b.append(localized(element('small'),()=>log.started_at
   ?[formatDate(log.started_at),log.status&&t(log.status)].filter(Boolean).join(' · ')
   :log.short_id));
 }else if(r.relative&&r.relative!==r.label)b.append(element('small',r.relative));
 line.append(b);return line;
}
async function modelFileDetails(r,{scroll=true}={}){
 active=r.id;
 previewRequest?.abort();
 const request=previewRequest=new AbortController();
 for(const b of root.querySelectorAll('[data-file]'))b.setAttribute('aria-current',String(b.dataset.file===active));
 const pane=$('model-file-detail'), header=element('div'), actions=element('div'), preview=element('div');
 if(blobURL){URL.revokeObjectURL(blobURL);blobURL='';}
 header.className='preview-header';actions.className='actions';preview.id='preview';
 actions.append(desktopAction('folder',folder('folder',r.id)),desktopAction('openFile',async()=>{
  if(!confirm(t('confirmFile')))return;
  await api('/api/action',{action:'open_file',id:r.id});
 }));
 if(guest)actions.append(label('small','desktopOnly'));
 const title=localized(element('h2'),()=>modelFileLabel(r));
 if(r.html_log)title.title=r.relative||r.label;
 header.append(title,actions);pane.replaceChildren(header,preview);
 preview.append(label('p','previewLoading'));
 if(scroll&&matchMedia('(max-width:760px)').matches)header.scrollIntoView({block:'start'});
 const fail=error=>{
  if(!request.signal.aborted&&preview.isConnected){
   preview.replaceChildren(localized(element('p'),()=>t('actionError')+' · '+error.message));
  }
 };
 try{
  if(r.type==='process_log')await chapters(r,0);
  else if(/\.(md|txt|html?|pdf|xlsx|json|jsonl|ya?ml|log|toml)$/i.test(r.label) || /^(basic_test|detailed_alpha_data)\.tar$/i.test(r.label))await file(r,0,r.label,{signal:request.signal,fail});
  else preview.replaceChildren(label('p','noPreview'));
 }catch(error){fail(error);}
}
function setupMailManagement(sort){
 const pane=$('management'), filters=$('preview-page').querySelector('.catalog-filters');
 const actions=field('mail-management-actions','manageMail','div'), table=element('div');
 filters.open=true;
 actions.className='toolbar';
 actions.setAttribute('role','group');
 table.id='mail-management-table';table.className='management-table';
 pane.classList.add('mail-management');
 pane.append(filters,actions,$('notice'),sort,$('count'),table,$('mail-pages'));
 $('preview-page').hidden=true;pane.hidden=false;
}
function renderMailManagement(pageRows){
 const selectable=new Map(pageRows.filter(row=>!row.readonly).map(row=>[row.id,row.label]));
 for(const id of selectedMail)if(!selectable.has(id))selectedMail.delete(id);
 const view=$('view').value;
 const operations=view==='trash'?['restore','purge']:[view==='archived'?'unarchive':'archive','delete'];
 const buttons=operations.map(key=>action(key,()=>applyMailOperation(key,selectable)));
 const selectAll=action('selectPage',()=>{
  for(const id of selectable.keys())selectedMail.add(id);
  renderMailManagement(pageRows);
 });
 const clear=action('clear',()=>{
  selectedMail.clear();
  renderMailManagement(pageRows);
 });
 const selectedCount=localized(element('small'),()=>tr('已选 ','Selected ')+items(selectedMail.size));
 selectedCount.setAttribute('role','status');
 const updateSelection=()=>{
  selectAll.disabled=selectable.size===selectedMail.size;
  clear.disabled=!selectedMail.size;
  for(const button of buttons)button.disabled=clear.disabled;
  for(const update of bindings.get(selectedCount))update();
 };
 updateSelection();
 $('mail-management-actions').replaceChildren(selectAll,clear,...buttons,selectedCount);
 const table=element('table'), header=table.createTHead().insertRow(), body=table.createTBody();
 header.append(...['select','subject','host','Date'].map(key=>label('th',key)));
 for(const mail of pageRows){
  const row=body.insertRow(), check=element('input');
  check.type='checkbox';check.checked=selectedMail.has(mail.id);check.disabled=Boolean(mail.readonly);
  localized(check,()=>t('select')+' '+mail.label,'aria-label');
  check.onchange=()=>{
   if(check.checked)selectedMail.add(mail.id);else selectedMail.delete(mail.id);
   updateSelection();
  };
  row.insertCell().append(check);
  const subject=row.insertCell();
  subject.textContent=mailSubject(mail);subject.title=mail.label;
  if(mail.outbound)subject.append(' ',outboundTag());
  row.insertCell().textContent=mail.host;
  localized(row.insertCell(),()=>mail.stamp?formatDate(mail.stamp):t('unknown'));
 }
 $('mail-management-table').replaceChildren(pageRows.length?table:label('p','noMail'));
}
async function applyMailOperation(key,labels){
 const refreshButton=$('refresh'), ids=[...selectedMail];
 if(refreshButton.disabled||!ids.length)return;
 if(['delete','purge'].includes(key)&&!confirm(t(key)+' '+items(ids.length)+'?'))return;
 refreshButton.disabled=true;
 let result;
 try{
  result=await (await api('/api/action',{action:key,ids})).json();
 }finally{
  refreshButton.disabled=false;
 }
 for(const item of result)if(item.ok)selectedMail.delete(item.id);
 await refresh();
 const failures=result.filter(item=>!item.ok).map(item=>(labels.get(item.id)||item.id)+' · '+item.error);
 setNotice(()=>[t('processed')+' '+items(result.length-failures.length),...failures].join('\n'));
}
async function downloadOriginal(r,index){
 const response=await api(url('/api/file',{id:r.id,index}));
 const anchor=element('a'), downloadURL=URL.createObjectURL(await response.blob());
 anchor.href=downloadURL;anchor.download='message.eml';anchor.click();
 setTimeout(()=>URL.revokeObjectURL(downloadURL),30000);
}
async function file(r,index,name,options){
 if(modelPage&&/\.html?$/i.test(name)){
  const target=$('preview');
  const {html}=await (await api(url('/api/preview-html',{id:r.id,index}))).json();
  if(options.signal.aborted||!target.isConnected)return;
  target.replaceChildren(html?staticHtmlFrame(html,name):label('p','previewEmpty'));
  return;
 }
 if(name.toLowerCase().endsWith('.xlsx') || (modelPage && /^(basic_test|detailed_alpha_data)\.tar$/i.test(name)))return spreadsheet(r,index);
 const target=$('preview');
 bindings.delete(target);
 const response=await api(url('/api/file',{id:r.id,index}));
 if(!target?.isConnected)return;
 const mime=response.headers.get('Content-Type');
 if(mime.startsWith('text/')&&mime!=='text/html'||mime==='application/json'){
  let content=await response.text();
  if(mime==='application/json')try{content=JSON.stringify(JSON.parse(content),null,2);}catch{}
  if(target.isConnected)target.replaceChildren(content.trim()?element('pre',content):label('p','previewEmpty'));
  return;
 }
 if(mime==='application/pdf'){
  const bytes=new Uint8Array(await response.arrayBuffer());
  if(options.signal.aborted||!target.isConnected)return;
  if(!bytes.length){target.replaceChildren(label('p','previewEmpty'));return;}
  const {showPdf}=await import('/monitor-pdf-reader.mjs');
  await showPdf(target,bytes,{...options,translate:t,button:action});
  return;
 }
 const blob=await response.blob();
 if(!target.isConnected)return;
 if(modelPage&&!['text/html','application/pdf'].includes(blob.type)){
  localized(target,()=>t('noPreview'));return;
 }
 if(blobURL)URL.revokeObjectURL(blobURL);
 blobURL=URL.createObjectURL(blob);
 if(['text/html','application/pdf'].includes(blob.type)){
  const frame=element('iframe');if(blob.type==='text/html')frame.setAttribute('sandbox','');frame.title=name;
  frame.src=blobURL;target.replaceChildren(frame);
 }else if(!modelPage&&blob.type.startsWith('image/')){
  const image=element('img');image.src=blobURL;image.alt=name;target.replaceChildren(image);
 }else{
  const anchor=localized(element('a'),()=>t('download')+' '+name);
  anchor.href=blobURL;anchor.download=name;target.replaceChildren(anchor);
  if(modelPage)anchor.click();
 }
}
async function spreadsheet(r,index,sheet=''){
 const target=$('preview');
 bindings.delete(target);localized(target,()=>t('loadSheet'));
 const workbook=await (await api(url('/api/spreadsheet',{id:r.id,index,sheet}))).json();
 if(!target.isConnected)return;
 const select=field('sheet-select','worksheet');
 select.append(...workbook.sheets.map(name=>new Option(name,name)));
 select.value=workbook.sheet;
 select.onchange=()=>spreadsheet(r,index,select.value).catch(e=>setNotice(()=>t('actionError')+' · '+e.message));
 const grid=element('div'), table=element('table');grid.className='sheet';
 for(const values of workbook.rows){
  const row=table.insertRow();
  for(const value of values)row.insertCell().textContent=value;
 }
 grid.append(table);
 bindings.delete(target);target.replaceChildren(select,label('small','sheetLimit'),grid);
}
function link(run,key,prefix=''){
 const a=localized(element('a'),()=>t(key)+prefix);
 localized(a,()=>monitorNavigation.address(url(other,{run}),lang),'href');
 if(options.related) a.onclick=event=>{
  if(event.metaKey||event.ctrlKey||event.shiftKey||event.altKey)return;
  event.preventDefault();options.related(run);
 };
 else{a.target='_blank';a.rel='noopener';}
 return a;
}
function staticHtmlFrame(html,name,doc=document){
 const frame=doc.createElement('iframe');
 frame.setAttribute('sandbox','');
 frame.referrerPolicy='no-referrer';
 frame.title=name;
 frame.srcdoc=html;
 return frame;
}
async function mailHtmlFrame(r,index,name,doc=document){
 const response=await api(url('/api/mail-html',{id:r.id,index}));
 const {html}=await response.json();
 return staticHtmlFrame(html,name,doc);
}
async function openMailHtml(r,index,name){
 const tab=window.open('','_blank');
 if(!tab)throw Error(t('htmlPopupBlocked'));
 try{
  tab.opener=null;
  tab.document.title=name;
  const frame=await mailHtmlFrame(r,index,name,tab.document);
  if(tab.closed)return;
  tab.document.body.style.margin='0';
  frame.style.cssText='position:fixed;inset:0;display:block;width:100%;height:100%;border:0';
  tab.document.body.replaceChildren(frame);
 }catch(error){
  tab.close();
  throw error;
 }
}
async function chapters(r,page){
 const target=$('preview');
 const data=await (await api(url('/api/chapters',{id:r.id,page,run:filters.get('run')||''}))).json();
 if(!target?.isConnected)return;
 target.replaceChildren();
 if(!data.pages)target.append(label('p','noChapters'));
 for(const c of data.chapters){
  const section=element('details'), idx=c.title.lastIndexOf(' · ');
  section.open=target.children.length===0;
  section.append(element('summary',c.title),link(c.title.slice(idx+3),'related'),element('pre',c.content));
  if(c.truncated)section.append(label('small','truncatedModel'));
  target.append(section);
 }
 if(page>0)target.append(action('previous',()=>chapters(r,page-1)));
 if(page+1<data.pages)target.append(action('next',()=>chapters(r,page+1)));
}
function showMailSelection(row){
 if(row){
  details(row).catch(error=>setNotice(()=>t('actionError')+' · '+error.message));
 }else{
  active='';
  if(blobURL){URL.revokeObjectURL(blobURL);blobURL='';}
  const pane=$('detail');
  bindings.delete(pane);localized(pane,()=>t('selectMail'));
 }
}
async function details(r){
 previewRequest?.abort();
 active=r.id;
 for(const b of root.querySelectorAll('[data-file]'))b.setAttribute('aria-current',String(b.dataset.file===active));
 const pane=$('detail'), header=element('div');
 bindings.delete(pane);header.className='row mail-heading';
 if(blobURL){URL.revokeObjectURL(blobURL);blobURL='';}
 header.append(element('h2',r.label));pane.replaceChildren(header);
 if(r.outbound)header.append(outboundTag());
 const controls=element('div'), open=action('mailOpen',folder('folder',r.id));
 controls.className='actions';
 localized(open,()=>t('folder'),'title');
 open.disabled=guest||Boolean(r.trashed);
 if(guest)localized(open,()=>t('desktopOnly'),'title');
 controls.append(mailAnnotationButton(r,'hidden',false),mailAnnotationButton(r,'flagged',false),open);
 header.append(controls);
 if(r.trashed){pane.append(label('p','mustRestore'));return;}

 const section=(key,expanded)=>{
  const node=element('details');node.className='mail-section';node.open=expanded;
  node.append(label('summary',key));return node;
 };
 const info=section('mailInfo',false), body=section('mailBody',true);
 body.classList.add('mail-body');
 const attachments=section('mailAttachments',true), preview=element('div');
 preview.id='mail-preview';
 const values=element('dl');values.className='properties';
 const field=(key,value)=>{if(value)values.append(label('dt',key),localized(element('dd'),typeof value==='function'?value:()=>value));};
 const m=r.metadata;
 field('mailType',()=>t(r.mail_type||'other'));
 field('mailTime',()=>r.stamp?formatDate(r.stamp):t('unknown'));
 field('host',[r.host,m.source].filter(Boolean).join(' · '));
 field('mailTask',m.task);field('mailScript',m.script);
 field('status',()=>t(mailStatus(r)));field('smtp',()=>t(m.smtp_status||'unknown'));
 field('started',m.started_at?()=>formatDate(m.started_at):null);
 field('finished',m.finished_at?()=>formatDate(m.finished_at):null);
 field('Git HEAD',m.revision);field('runId',m.task_run_id);
 field('missing',m.missing_attachments?.join(', '));
 const links=element('div');links.className='actions';
 for(const id of m.model_runs||[])links.append(link(id,'modelRun',' '+id.slice(0,8)));
 const originalIndex=r.mail_parts?.indexOf('original')??-1;
 info.append(values,links);
 if(originalIndex>=0){
  links.append(action('original',()=>downloadOriginal(r,originalIndex)));
  info.addEventListener('toggle',async()=>{
   if(!info.open||info.dataset.headers)return;
   info.dataset.headers='loading';
   try{
    const headers=await (await api(url('/api/mail-headers',{id:r.id}))).json();
    for(const [key,value] of Object.entries(headers))field(key,value);
    info.dataset.headers='loaded';
   }catch(error){delete info.dataset.headers;setNotice(()=>t('actionError')+' · '+error.message);}
  });
 }
 const buttons=element('div');buttons.className='actions';
 r.files.forEach((name,index)=>{
  if(r.mail_parts?.[index])return;
  buttons.append(button(name,async()=>{
   if(!guest&&localStorage.getItem('learndl-mail-attachment-mode')==='open'){
    if(/\.html?$/i.test(name)){await openMailHtml(r,index,name);return;}
    await api('/api/action',{action:'open_attachment',id:r.id,index});
    return;
   }
   previewRequest?.abort();
   const request=previewRequest=new AbortController();
   if(blobURL){URL.revokeObjectURL(blobURL);blobURL='';}
   const target=element('div');target.id='preview';
   preview.replaceChildren(element('h2',name),target);
   if(matchMedia('(max-width:760px)').matches)preview.scrollIntoView({block:'start'});
   const fail=error=>{
    if(!request.signal.aborted&&target.isConnected)target.textContent=t('actionError')+' · '+error.message;
   };
   try{
    if(/\.html?$/i.test(name)){
     const frame=await mailHtmlFrame(r,index,name);
     if(!request.signal.aborted&&target.isConnected)target.replaceChildren(frame);
    }else await file(r,index,name,{signal:request.signal,fail});
   }catch(error){fail(error);}
  }));
 });
 attachments.append(buttons.childElementCount?buttons:label('p','noAttachments'));
 const content=element('pre'), bodyIndex=r.mail_parts?.indexOf('body')??-1;
 body.append(content);pane.append(info,body,attachments,preview);
 if(bodyIndex<0&&!r.publisher_copy){localized(content,()=>t('noBody'));return;}
 const response=await api(r.publisher_copy ? url('/api/publisher-mail-body',{id:r.id}) :
   url('/api/file',{id:r.id,index:bodyIndex}));
 const message=r.publisher_copy ? (await response.json()).body : await response.text();
 if(message.trim())content.textContent=message;else localized(content,()=>t('noBody'));
}
const ticketPoll=modelPage&&managing?setInterval(async()=>{
 if(!root.isConnected||document.hidden||root.closest('[hidden]')||root.querySelector('dialog[open]')||refreshing||
    root.contains(document.activeElement)&&document.activeElement.matches('input'))return;
 refreshing=true;
 try{
  const data=await (await api('/api/model-management')).json();
  if(managementStateKey(data.tickets||[],data.warnings||[],data.records||[])!==managementSignature)
   await renderManagement(managementExpanded?undefined:data);
 }catch(error){
  if(error.name!=='AbortError')$('management-error').textContent=t('catalogError')+' · '+error.message;
 }finally{refreshing=false;}
},15000):null;
if(!modelPage||!managing)setup();
restorePage();
if(!managing&&filters.has('archived'))$('view').value=filters.get('archived')==='1'?'archived':'active';
async function load(force=false){
 if(modelPage&&managing){await refreshManagement(force);return;}
 await refresh();
 if(modelPage&&active){
  const row=shown.find(row=>row.id===active);
  if(row)await modelFileDetails(row,{scroll:false});
 }
}
return {
 load, save:savePage,
 display(language, layout){
  const changed=lang!==language;
  lang=language;
  if(modelPage&&managing&&changed)void refreshManagement();
  if(modelPage&&!managing)root.querySelector('.layout').dataset.layout=layout;
  updateLanguage();
 },
 dispose(){
  if(ticketPoll!==null)clearInterval(ticketPoll);
  events.abort();
  previewRequest?.abort();
  if(blobURL)URL.revokeObjectURL(blobURL);
 },
};
}
