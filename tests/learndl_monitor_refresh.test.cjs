/* Exercise real console JavaScript with two browser-like sessions. */
const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const source=fs.readFileSync('src/api/learndl_monitor/index.html','utf8').split('<script>')[1].split('</script>')[0];
const tick=()=>new Promise(resolve=>setImmediate(resolve));
const ok=services=>({ok:true,status:200,json:async()=>({services})});
function page(fetch,bus=[]){
 const listeners={},elements={},events={};
 class Channel{
  constructor(){bus.push(this);}
  postMessage(data){for(const other of bus)if(other!==this)queueMicrotask(()=>other.onmessage?.({data}));}
 }
 const context=vm.createContext({fetch,URL,URLSearchParams,AbortController,queueMicrotask,setTimeout,clearTimeout,setInterval:()=>{},BroadcastChannel:Channel,
  DOMParser:class{parseFromString(){return {querySelector:()=>({content:'new-token'})};}},
  sessionStorage:{setItem(){}},localStorage:{getItem:()=>null,setItem(){}},history:{replaceState(){}},location:new URL('http://127.0.0.1:8500/'),
  document:{hidden:false,querySelector:()=>({content:'old-token'}),getElementById:id=>elements[id]??=( {} ),addEventListener:(name,callback)=>events[name]=callback},
  window:{addEventListener:(name,callback)=>listeners[name]=callback},
 });
 vm.runInContext(fs.readFileSync('src/api/learndl_monitor/navigation.js','utf8'),context);
 vm.runInContext(source,context);
 vm.runInContext('render=()=>{}',context);
 return {context,listeners,events,elements,refresh:()=>vm.runInContext('refresh()',context)};
}
test('a change in one console refreshes the other without navigation',async()=>{
 const bus=[];let state='running',reads=0;
 const fetch=async()=>{reads++;return ok([{id:'tasks',state}]);};
 const first=page(fetch,bus),second=page(fetch,bus);
 await tick();await tick();
 state='stopped';await first.refresh();await tick();await tick();
 assert.equal(vm.runInContext('services[0].state',second.context),'stopped');
 const stableReads=reads;await tick();assert.equal(reads,stableReads,'broadcasts must settle');
});
test('focus and visibility refresh immediately and failures clear on recovery',async()=>{
 let failing=true,calls=0;
 const current=page(async()=>{calls++;if(failing)throw Error('offline');return ok([]);});
 await tick();assert.equal(current.elements.notice.textContent,'offline');
 failing=false;current.listeners.focus();await tick();
 assert.equal(current.elements.notice.textContent,'');
 const before=calls;current.events.visibilitychange();await tick();assert.ok(calls>before);
});
test('overlapping refreshes are serialized and rerun after pending response',async()=>{
 let release,calls=0;
 const current=page(()=>{calls++;return calls===1?new Promise(resolve=>release=resolve):Promise.resolve(ok([]));});
 current.listeners.focus();current.listeners.online();assert.equal(calls,1);
 release(ok([]));await tick();await tick();assert.equal(calls,2);
});
test('an old tab recovers credentials after a server restart',async()=>{
 const calls=[];
 const current=page(async(path,options)=>{
  calls.push(path);
  if(path==='/?recovery=1')return {ok:true,text:async()=>'<meta name="console-token" content="new-token">'};
  return options.headers.Authorization==='Bearer new-token'?ok([]):{status:403,ok:false};
 });
 await tick();await tick();
 assert.deepEqual(calls,['/api/services','/?recovery=1','/api/services']);
 assert.equal(current.elements.notice.textContent,'');
});

test('console restart confirms once and waits for the new instance before reloading',async()=>{
 const operations=[];
 let reconnects=0,reloads=0;
 const current=page(async(path,options)=>{
  if(path==='/api/restart'){
   operations.push(JSON.parse(options.body));
   return {ok:true,json:async()=>({instance:'old'})};
  }
  if(operations.length&&++reconnects===1)throw Error('Restarting');
  return {ok:true,json:async()=>({services:[],instance:reconnects>2?'new':'old'})};
 });
 await tick();
 current.context.location.reload=()=>{reloads++;};
 current.context.confirm=()=>false;
 await current.elements['restart-console'].onclick();
 assert.deepEqual(operations,[]);
 current.context.confirm=()=>true;
 current.context.setTimeout=(callback,delay)=>delay===500?queueMicrotask(callback):undefined;
 await current.elements['restart-console'].onclick();
 assert.deepEqual(operations,[{}]);
 assert.equal(reconnects,3);
 assert.equal(reloads,1);
});

test('bulk restart sends the identities of running services only',async()=>{
 const services=[
  {id:'tasks',state:'running',pid:42,created:100,zh:'任务中心'},
  {id:'storage',state:'stopped',zh:'存储洞察'},
 ];
 let targets;
 const current=page(async(path,options)=>{
  if(path!=='/api/restart-services')return ok(services);
  targets=JSON.parse(options.body).targets;
  return {ok:true,json:async()=>({restart_batch:null})};
 });
 await tick();
 current.context.confirm=message=>{
  assert.match(message,/任务中心/);
  assert.doesNotMatch(message,/存储洞察/);
  return true;
 };
 await current.elements['restart-services'].onclick();
 assert.deepEqual(targets,[{id:'tasks',pid:42,created:100}]);
});
test('mobile service links keep the browser host, port, deep link and language', async()=>{
 const current=page(async()=>ok([]));
 await tick();
 current.context.location=new URL('https://console.fixture.ts.net/');
 vm.runInContext("lang='en'",current.context);
 const link=address=>vm.runInContext('serviceAddress('+JSON.stringify(address)+')',current.context);
 assert.equal(link('http://127.0.0.1:8507/preview?run=a#details'),
  'https://console.fixture.ts.net:8507/preview?run=a&lang=en#details');
 current.context.location=new URL('http://127.0.0.1:8500/');
 assert.equal(link('http://127.0.0.1:8503/report'),'http://127.0.0.1:8503/report?lang=en');
});
test('mobile startup waits for publication of the requested port', async()=>{
 const current=page(async()=>ok([]));
 await tick();
 current.context.location=new URL('https://console.fixture.ts.net/');
 let checks=0;
 current.context.fetch=async path=>{
  assert.equal(path,'/monitor-navigation.js');
  return {ok:true,headers:{get:()=>++checks===1?'443,8500':'443,8500,8505'}};
 };
 current.context.setTimeout=(callback,delay)=>delay===500?queueMicrotask(callback):undefined;
 await vm.runInContext("monitorNavigation.waitForRoute('http://127.0.0.1:8505', 'zh')",current.context);
 assert.equal(checks,2);
});

test('service restart returns to the same service page and uses the new storage token', async()=>{
 const current=page(async()=>ok([]));
 await tick();
 const resolve=(id,url,path)=>vm.runInContext(
  `restartIntent.set('return-to', ${JSON.stringify(path)});restartReturnAddress(${JSON.stringify({id,url})})`,current.context);
 assert.equal(resolve('tasks','http://127.0.0.1:8502','/remote?host=server#state'),
  'http://127.0.0.1:8502/remote?host=server&lang=zh#state');
 assert.equal(resolve('storage','http://127.0.0.1:8503/new-token','/old-token'),
  'http://127.0.0.1:8503/new-token?lang=zh');
 assert.equal(resolve('tasks','http://127.0.0.1:8502','//other.invalid/path'),
  'http://127.0.0.1:8502/?lang=zh');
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

test('maintenance requests explain old console HTML responses and preserve JSON errors', async()=>{
 const warningBar=fs.readFileSync('src/api/learndl_monitor/warning_bar.js','utf8');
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
