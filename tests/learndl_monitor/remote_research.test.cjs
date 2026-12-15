const fs = require('node:fs');
const assert = require('node:assert/strict');
class Element {
  constructor(tag) {this.tag=tag; this.children=[];}
  setAttribute(){}
  append(...children){this.children.push(...children)}
  replaceChildren(...children){this.children=children}
  find(label) {return this.textContent===label ? this : this.children.map(c=>c.find(label)).find(Boolean)}
  get value() {return this._value ?? this.children[0]?.textContent ?? ''}
  set value(v) {this._value=v}
}
const storage=new Map()
global.localStorage={getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v)};
global.document={createElement:tag=>new Element(tag)};
const content=new Element('div');
const section={open:true,querySelector:()=>({}),lastElementChild:content,addEventListener:()=>{}}
const mount = new Function(fs.readFileSync('src/api/learndl_monitor/archive/remote_research.js','utf8')+'\nreturn mountRemoteResearch;')()
const calls=[];
const api=async(_,payload)=>{
    calls.push(payload.operation || 'status')
    if(payload.operation==='training.catalog')return {request_id:'catalog1',receipt:{id:'catalog1',state:'succeeded',result:{code:'training_catalog',plans:[{plan:'current/example',fingerprint:'1'.repeat(64)}]}}}
    return {request_id:'request1',receipt:{id:'request1',state:'unavailable',result:{code:'scheduler_contract_not_installed'}}}
}
const app=mount(section,{language:'en',api});
app.target('linux');
async function click(label){
    content.find(label).onclick();
    await new Promise(resolve=>setImmediate(resolve))
}
require('node:test').test('Unavailable receipt permits a fresh training request after reload', async()=>{
    await click('Fetch approved plans');
    await click('Register one training run');
    app.target(null);
    app.target('linux');
    await click('Fetch approved plans');
    await click('Register one training run');
    assert.deepEqual(calls,['training.catalog','training.submit','training.catalog','training.submit'])
});

require('node:test').test('Retry retains the queried training ID after refreshing the catalog', async()=>{
    const sent = [];
    const trainingId = 'a'.repeat(32);
    const catalogId = 'c'.repeat(32);
    const panel = mount(section,{language:'en',api:async(_,payload)=>{
        sent.push(payload);
        if (payload.operation === 'training.catalog') return {
            request_id:catalogId,receipt:{id:catalogId,state:'succeeded',result:{code:'training_catalog',
            plans:[{plan:'current/example',fingerprint:'1'.repeat(64)}]}}};
        if (payload.operation === 'training.submit') return {request_id:trainingId,status:'uncertain'};
        if (payload.resend) return {request_id:payload.request_id,status:'pending',retry_channels:['ssh','ticket']};
        return {receipt:null,retry_channels:['ssh','ticket']};
    }});
    panel.target('retry-host');
    await click('Fetch approved plans');
    await click('Register one training run');
    panel.target(null);
    panel.target('retry-host');
    await click('Fetch approved plans');
    await click('Register one training run');
    await click('Retry over SSH');
    assert.deepEqual(sent.at(-1),{host:'retry-host',request_id:trainingId,resend:true,channel:'ssh'});
});

require('node:test').test('Expired pending training is cleared before a new registration', async()=>{
    const sent = [];
    const panel = mount(section,{language:'en',api:async(_,payload)=>{
        sent.push(payload.operation || 'lookup');
        if (payload.operation === 'training.catalog') return api(null, payload);
        if (payload.operation === 'training.submit') return {request_id:'old',status:'pending'};
        return {request_id:'old',status:'expired',receipt:null,retry_channels:[]};
    }});
    panel.target('expired-host');
    await click('Fetch approved plans');
    await click('Register one training run');
    await click('Register one training run');
    panel.target(null);
    panel.target('expired-host');
    await click('Fetch approved plans');
    await click('Register one training run');
    assert.deepEqual(sent,['training.catalog','training.submit','lookup','training.catalog','training.submit']);
});
