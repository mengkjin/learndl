/* Exercise real console JavaScript with two browser-like sessions. */
const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const ok=services=>({ok:true,status:200,json:async()=>({services})});
const navigation=fs.readFileSync('src/api/web/navigation.js','utf8');
const settings=fs.readFileSync('src/api/learndl_monitor/archive/settings.js','utf8');

test('a ready replacement console reloads the same page once and saves its tabs', ()=>{
 const reloads=[], snapshots=[];
 const context=vm.createContext({
  document:{documentElement:{dataset:{}},getElementById:()=>({hidden:true})},
  localStorage:{getItem:()=>null},
  sessionStorage:{setItem:(_,value)=>snapshots.push(JSON.parse(value))},
  location:{reload:()=>reloads.push(true)},
  window:{}, ResizeObserver:class {},
  createArchiveSettings:()=>({update(){},poll(){}}),
 });
 vm.runInContext(fs.readFileSync('src/api/learndl_monitor/project_archive.js','utf8'),context);
 vm.runInContext(`const archive=createProjectArchive({language:()=>'en',
   catalog:{views:{},preferences:{},console_instance:'before'}});
   archive.update({instances:[],model_services:[]});
   archive.update({instances:[],model_services:[],console_instance:'before'});`,context);
 assert.equal(reloads.length,0);
 vm.runInContext(`archive.update({console_instance:'after'});
   archive.update({console_instance:'after'});`,context);
 assert.equal(reloads.length,1);
 assert.equal(snapshots.length,1);
});

test('process replacement is detected only after the service is ready', ()=>{
 const context=vm.createContext({});
 vm.runInContext(fs.readFileSync('src/api/learndl_monitor/project_archive.js','utf8'),context);
 const identity=state=>vm.runInContext('readyServiceIdentity('+JSON.stringify(state)+')',context);
 const service={pid:17,created:100,state:'running',url:'http://localhost:8508'};
 assert.equal(identity({...service,state:'starting'}),null);
 assert.equal(identity({...service,state:'scanning'}),identity(service));
 assert.notEqual(identity({...service,created:200}),identity(service));
});

test('Archive recovery restarts the confirmed process and stays on the page after rejection', async () => {
 const script = fs.readFileSync('src/api/learndl_monitor/archive/connect.html', 'utf8').split('<script>')[1].split('</script>')[0];
 const requests = [], redirects = [];
 let click, confirmed = false, accepted = false;
 const button = {
  dataset: {pid: '871', created: '1234.125', token: 'fixture'},
  addEventListener: (_, listener) => { click = listener; },
 };
 const message = {}, link = {href: '/?lang=en'};
 vm.runInNewContext(script, {
  document: {
   body: {dataset: {}}, documentElement: {lang: 'en'},
   getElementById: id => ({'recover-archive': button, 'archive-destination': link, 'connection-status': message})[id],
  },
  window: {confirm: text => { assert.match(text, /871/); return confirmed; }},
  location: {replace: url => redirects.push(url)},
  fetch: async (path, options) => {
   requests.push([path, options.method, options.headers.Authorization, JSON.parse(options.body)]);
   return {ok: accepted, json: async () => ({error: 'operation in progress'})};
  },
 });
 await click();
 assert.equal(requests.length, 0);
 confirmed = true;
 await click();
 assert.equal(message.textContent, 'operation in progress');
 assert.equal(button.disabled, false);
 assert.deepEqual(redirects, []);
 accepted = true;
 await click();
 assert.deepEqual(requests[1], ['/api/action', 'POST', 'Bearer fixture',
  {service: 'experiments', action: 'restart', pid: 871, created: 1234.125}]);
 assert.deepEqual(redirects, ['/?lang=en']);
});

test('mobile service links keep the browser host, port, deep link and language', ()=>{
 const context=vm.createContext({URL,window:{},document:{},location:new URL('https://console.fixture.ts.net/')});
 vm.runInContext(navigation,context);
 assert.equal(vm.runInContext("monitorNavigation.address('http://127.0.0.1:8507/preview?run=a#details','en')",context),
  'https://console.fixture.ts.net:8507/preview?run=a&lang=en#details');
});

test('mobile startup waits for publication of the requested port', async()=>{
 let checks=0;
 const context=vm.createContext({
  URL,AbortController,location:new URL('https://console.fixture.ts.net/'),window:{},document:{},
  clearTimeout(){},setTimeout:(callback,delay)=>delay===500?queueMicrotask(callback):undefined,
  fetch:async path=>{
   assert.equal(path,'/monitor-navigation.js');
   return {ok:true,headers:{get:()=>++checks===1?'443,8500':'443,8500,8505'}};
  },
 });
 vm.runInContext(navigation,context);
 await vm.runInContext("monitorNavigation.waitForRoute('http://127.0.0.1:8505', 'zh')",context);
 assert.equal(checks,2);
});

test('closed restart results stay closed on reentry and a new batch is shown', async()=>{
 const memory=new Map();
 const status={active:false,services:{tasks:{id:'tasks',pid:42,state:'restarted'}}};
 let batch={...status,id:'first'};
 function page(){
  const element=()=>({hidden:true,children:[],
   append(...children){this.children.push(...children);},
   replaceChildren(...children){this.children=children;},
  });
  const banner=element();
  const listeners={};
  const context=vm.createContext({
   localStorage:{getItem:key=>memory.get(key),setItem:(key,value)=>memory.set(key,value)},
   sessionStorage:{getItem:()=>null},
   document:{getElementById:id=>id==='archive-batch'?banner:null,createElement:element},
   addEventListener:(type,listener)=>{listeners[type]=listener;},
   api:async()=>({restart_batch:batch,services:[],preferences:{order:[],hidden:[]}}),
  });
  vm.runInContext(settings,context);
  vm.runInContext(`const controller=createArchiveSettings({
   api,tr:(_zh,en)=>en,serviceIds:{},titles:{},preferences:{order:[],hidden:[]},onResearch(){}
  });`,context);
  return {banner,listeners,poll:()=>vm.runInContext('controller.poll(true)',context)};
 }
 const first=page(), second=page();
 await first.poll();
 await second.poll();
 assert.equal(first.banner.hidden,false);
 first.banner.children.find(child=>child.textContent==='Dismiss results').onclick();
 assert.equal(first.banner.hidden,true);
 const [key,newValue]=Array.from(memory.entries())[0];
 second.listeners.storage({key,newValue});
 assert.equal(second.banner.hidden,true);
 const fresh=page();
 await fresh.poll();
 assert.equal(fresh.banner.hidden,true);
 batch={...status,id:'second'};
 await fresh.poll();
 assert.equal(fresh.banner.hidden,false);
 assert.equal(fresh.banner.children[0].textContent,'Service restart results');
});

test('inline restart checks the active service origin and PID before submitting', async()=>{
 const bridge=fs.readFileSync('src/api/learndl_monitor/restart_bridge.html','utf8').split('<script>')[1].split('</script>')[0];
 const before={id:'tasks',state:'running',pid:42,created:100,url:'http://127.0.0.1:8502'};
 async function run(origin,pid){
  let receive;
  const operations=[],messages=[];
  const parent={postMessage:(data,target)=>{assert.equal(target,origin);messages.push(data.type);}};
  const window={addEventListener:(name,fn)=>{receive=fn;},removeEventListener(){}};
  const fetch=async(path,options)=>{
   if(path==='/api/action')operations.push(JSON.parse(options.body));
   return ok([operations.length?{...before,pid:77}:before]);
  };
  vm.runInNewContext(bridge,{parent,top:parent,window,fetch,URL,AbortSignal,
   location:new URL('http://127.0.0.1:8500'),document:{querySelector:()=>({content:'fixture'})},
   setTimeout:queueMicrotask,monitorNavigation:{waitForRoute:async()=>{}}});
  await receive({source:parent,origin,data:{type:'monitor-restart',service:'tasks',lang:'en',pid}});
  return {operations,messages};
 }
 const valid=await run('http://127.0.0.1:8502',42);
 assert.deepEqual(valid.operations,[{service:'tasks',action:'restart',pid:42,created:100}]);
 assert.deepEqual(valid.messages,['monitor-restart-accepted','monitor-restart-ready']);
 for(const [origin,pid] of [['http://127.0.0.1:8503',42],['http://127.0.0.1:8502',41],['https://other.invalid',42]]){
  assert.deepEqual((await run(origin,pid)).operations,[]);
 }
});

test('restart progress updates details without reopening a dismissed code warning', () => {
 const context=vm.createContext({document:{getElementById:()=>null}});
 vm.runInContext(fs.readFileSync('src/api/web/warning_bar.js','utf8'),context);
 const bar=vm.runInContext(`Object.assign(Object.create(MonitorWarningBar.prototype),
   {state:MonitorWarningBar.initialState(),render(){}})`,context);
 const update=(value,transient=true)=>bar.update([{id:'reload-services',
   fields:[{value:'worker.py'},{value,transient}]}],'en');
 bar.state.fingerprints.set('reload-services',JSON.stringify([null,null,null,[{value:'worker.py'}],null]));
 bar.state.closed=true;
 update('dirty');
 assert.equal(bar.state.closed,true);
 const cached=JSON.parse(JSON.stringify([...bar.state.fingerprints]));
 assert.equal(new Map(cached).get('reload-services'),
   JSON.stringify([null,null,null,[{value:'worker.py'},{value:'dirty',transient:true}],null]));
 update('settling');
 assert.equal(bar.state.closed,true);
 assert.equal(bar.entries[0].fields[1].value,'settling');
 update('failed',false);
 assert.equal(bar.state.closed,false);
 bar.state.closed=true;
 update('dirty');
 assert.equal(bar.state.closed,true);
 update('failed',false);
 assert.equal(bar.state.closed,false);
});

test('partial restart recovery keeps a warning dismissed until another worker fails', () => {
 const context=vm.createContext({document:{getElementById:()=>null}});
 vm.runInContext(fs.readFileSync('src/api/web/warning_bar.js','utf8'),context);
 const bar=vm.runInContext(`Object.assign(Object.create(MonitorWarningBar.prototype),
   {state:MonitorWarningBar.initialState(),render(){}})`,context);
 const tasks={id:'tasks',pid:11,created:100,name:['任务','Tasks'],files:['worker.py']};
 const mail={id:'mail_archive',pid:12,created:100,name:['邮件','Mail'],files:['mail.py']};
 const update=(targets,failed,guest)=>bar.update([{id:'reload-services',
   fields:[...targets.map(row=>({label:row.name,value:'PID '+row.pid+' · '+row.files.join(', ')})),
     {label:failed.map(row=>row.name[1]).join(', '),value:'failed',transient:false,
       failure_targets:failed.map(({id,pid,created})=>({id,pid,created}))}],
   solutions:guest ? [] : [{id:'restart',operation:'restart_dependencies',target:{targets}}]}],'en');
 for (const guest of [false,true]) {
   update([tasks,mail],[tasks,mail],guest);
   bar.state.closed=true;
   update([tasks],[tasks],guest);
   assert.equal(bar.state.closed,true);
   update([tasks,mail],[tasks],guest);
   assert.equal(bar.state.closed,false);
   bar.state.closed=true;
   update([tasks,mail],[tasks,mail],guest);
   assert.equal(bar.state.closed,false);
   bar.state.closed=true;
   update([{...tasks,files:['changed.py']}],[tasks],guest);
   assert.equal(bar.state.closed,false);
 }
});

test('restoring a dismissed warning accepts previously saved object fingerprints', () => {
 const context=vm.createContext({document:{getElementById:()=>null}});
 vm.runInContext(fs.readFileSync('src/api/web/warning_bar.js','utf8'),context);
 const bar=vm.runInContext(`Object.assign(Object.create(MonitorWarningBar.prototype),
   {state:MonitorWarningBar.initialState(),render(){}})`,context);
 const field={value:'Waiting for verification'};
 const saved=JSON.parse(JSON.stringify({
   closed:true,
   fingerprints:[['git',{content:JSON.stringify([null,null,null,[field],null]),failures:[]}]],
 }));
 bar.state={...bar.state,...saved,fingerprints:new Map(saved.fingerprints)};
 bar.update([{id:'git',fields:[field]}],'en');
 assert.equal(bar.state.closed,true);
 assert.equal(typeof bar.state.fingerprints.get('git'),'string');
});

test('maintenance requests explain old console HTML responses and preserve JSON errors', async()=>{
 const warningBar=fs.readFileSync('src/api/web/warning_bar.js','utf8');
 const context=vm.createContext({AbortSignal, document:{getElementById:()=>null}});
 vm.runInContext(warningBar,context);
 const request=(path,lang)=>vm.runInContext('monitorUpgradeRequest('+JSON.stringify(path)+
  ',"token",'+JSON.stringify(lang)+')',context);
 context.fetch=async()=>new Response('<!DOCTYPE html>',{status:404});
 await assert.rejects(request('/api/upgrade','zh'),/请重启 Learndl Monitor 控制台/);
 await assert.rejects(request('/api/upgrade/installation','en'),/Restart Learndl Monitor/);
 context.fetch=async()=>new Response('<!DOCTYPE html>',{status:502});
 await assert.rejects(request('/api/services','en'),/HTTP 502/);
 context.fetch=async()=>new Response('{"error":"The plan changed."}',{status:409});
 await assert.rejects(request('/api/upgrade','en'),/The plan changed/);
});

test('Watchdog approval opens a local terminal once and waits for server evidence', async () => {
 const elements=[];
 const context=vm.createContext({
  clearTimeout, setTimeout(fn){context.retry=fn;},
  document:{getElementById:()=>null,createDocumentFragment:()=>({append(e){elements.push(e);}}),
   createElement:tag=>({tag,setAttribute(){}})}
 });
 vm.runInContext(fs.readFileSync('src/api/web/warning_bar.js','utf8'),context);
 const bar=vm.runInContext('Object.create(MonitorWarningBar.prototype)',context);
 const target={revision:'a'.repeat(40),digest:'b'.repeat(64)};
 const solution={operation:'remote_install',target,label:['在终端授权安装','Authorize in Terminal']};
 const item={id:'installation:remote',solutions:[solution]};
 let calls=0;
 let finish;
 Object.assign(bar,{lang:'zh',localOperations:new Map([['remote_install',async pins=>{
  assert.deepEqual(pins,target);
  calls++;
  await new Promise(resolve=>{finish=resolve;});
 }]]),solutions:{dataset:{},querySelector:()=>({})},options:{replaceChildren(){}},
 render(){this.renderSolutions(item);}});
 bar.render();
 assert.equal(elements.at(-1).textContent,'在终端授权安装');
 const pending=elements.at(-1).onclick();
 await bar.handleOperation(solution,item.id);
 assert.equal(calls,1);
 finish();
 await pending;
 assert.match(elements.at(-1).textContent,/等待服务器回执/);
 assert.equal(bar.submitted,undefined);
 context.retry();
 assert.equal(elements.at(-1).tag,'button');
 item.solutions=[];
 bar.render();
 assert.equal(bar.solutions.hidden,true);
});
