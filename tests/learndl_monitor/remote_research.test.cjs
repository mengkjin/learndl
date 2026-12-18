const fs = require('node:fs');
const assert = require('node:assert/strict');
Object.defineProperty(globalThis, 'crypto', {value: require('node:crypto').webcrypto});
class Element {
  constructor(tag) {this.tag=tag; this.children=[];}
  setAttribute(){}
  append(...children){this.children.push(...children)}
  replaceChildren(...children){this.children=children}
  find(label) {return this.textContent===label ? this : this.children.map(c=>c.find(label)).find(Boolean)}
  findInput(placeholder) {return this.placeholder===placeholder ? this : this.children.map(c=>c.findInput(placeholder)).find(Boolean)}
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
    return {request_id:payload.request_id,receipt:{id:payload.request_id,state:'unavailable',
        result:{code:'scheduler_contract_not_installed'}}}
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
    let trainingId;
    const catalogId = 'c'.repeat(32);
    const panel = mount(section,{language:'en',api:async(_,payload)=>{
        sent.push(payload);
        if (payload.operation === 'training.catalog') return {
            request_id:catalogId,receipt:{id:catalogId,state:'succeeded',result:{code:'training_catalog',
            plans:[{plan:'current/example',fingerprint:'1'.repeat(64)}]}}};
        if (payload.operation === 'training.submit') {
            trainingId = payload.request_id;
            return {request_id:trainingId,status:'uncertain'};
        }
        if (payload.resend) return {request_id:payload.request_id,status:'pending',retry_channels:['ssh','ticket']};
        return {request_id:payload.request_id,receipt:null,status:'pending',retry_channels:['ssh','ticket']};
    }});
    panel.target('retry-host');
    await click('Fetch approved plans');
    await click('Register one training run');
    panel.target(null);
    panel.target('retry-host');
    await new Promise(resolve=>setImmediate(resolve));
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
        if (payload.operation === 'training.submit') return {request_id:payload.request_id,status:'pending'};
        return {request_id:payload.request_id,status:'expired',receipt:null,retry_channels:[]};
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


require('node:test').test('IC draft survives invalid dates and request errors, and resets on a host change', async()=>{
    const sent = [];
    const panel = mount(section,{language:'en',api:async(_,payload)=>{
        sent.push(payload);
        throw new Error('Temporary connection problem');
    }});
    panel.target('ic-host');
    const draft = {
        'A Model':'model-a','A Build':'build-a','A Fingerprint':'a'.repeat(64),
        'B Model':'model-b','B Build':'build-b','B Fingerprint':'b'.repeat(64),
        'Start date YYYYMMDD':'2026-12-12','End date YYYYMMDD':'20261214',
    };
    const enter = (placeholder,value) => {
        const input = content.findInput(placeholder);
        input.value = value;
        input.oninput?.();
    };
    const checkDraft = () => {
        for (const [placeholder,value] of Object.entries(draft)) {
            assert.equal(content.findInput(placeholder).value,value,placeholder);
        }
    };
    for (const [placeholder,value] of Object.entries(draft)) enter(placeholder,value);
    await click('Compare IC on common dates');
    assert.ok(content.find('Use YYYYMMDD for dates.'));
    assert.deepEqual(sent,[]);
    checkDraft();
    draft['Start date YYYYMMDD'] = '20261212';
    enter('Start date YYYYMMDD',draft['Start date YYYYMMDD']);
    await click('Compare IC on common dates');
    const id = sent[0].request_id;
    assert.match(id,/^[0-9a-f]{32}$/);
    assert.deepEqual(sent,[{host:'ic-host',operation:'analysis.ic',request_id:id,parameters:{
        left:{model:'model-a',build:'build-a',fingerprint:'a'.repeat(64)},
        right:{model:'model-b',build:'build-b',fingerprint:'b'.repeat(64)},
        start:20261212,end:20261214,
    }},{host:'ic-host',request_id:id,lookup:true}]);
    assert.ok(content.find('Temporary connection problem'));
    assert.ok(content.find('Mark as handled manually'));
    await click('Compare IC on common dates');
    assert.deepEqual(sent.at(-1),{host:'ic-host',request_id:id,lookup:true});
    assert.equal(sent.filter(item=>item.operation === 'analysis.ic').length,1);
    checkDraft();
    panel.target('another-host');
    for (const placeholder of Object.keys(draft)) assert.equal(content.findInput(placeholder).value,'',placeholder);
});

require('node:test').test('Reload after the first response is lost only checks the stored original ID', async()=>{
    const sent = [];
    let id;
    const lost = async(_,payload,retry,signal)=>{
        assert.ok(signal instanceof AbortSignal);
        sent.push(payload);
        if (payload.operation === 'training.catalog') return api(null,payload);
        if (payload.operation === 'training.submit') {
            assert.equal(retry,false);
            id = payload.request_id;
            assert.equal(JSON.parse(storage.get('learndl-research-pending:lost-response')).id,id);
        }
        throw new Error('Network temporarily unavailable');
    };
    mount(section,{language:'en',api:lost}).target('lost-response');
    await click('Fetch approved plans');
    await click('Register one training run');
    assert.deepEqual(sent.at(-1),{host:'lost-response',request_id:id,lookup:true});
    assert.ok(content.find('Mark as handled manually'));

    mount(section,{language:'en',api:async(_,payload)=>{
        sent.push(payload);
        return {request_id:id,receipt:{id,state:'succeeded',
            result:{code:'training_registered',request_id:id}}};
    }}).target('lost-response');
    await new Promise(resolve=>setImmediate(resolve));
    assert.deepEqual(sent.at(-1),{host:'lost-response',request_id:id,lookup:true});
    assert.equal(sent.filter(item=>item.operation === 'training.submit').length,1);
    assert.equal(sent.filter(item=>item.resend).length,0);
    assert.equal(JSON.parse(storage.get('learndl-research-pending:lost-response')),null);
});

require('node:test').test('Another tab cannot overwrite an unresolved request with catalog state', async()=>{
    const sent = [];
    const transport = async(_,payload)=>{
        if (payload.operation === 'training.catalog') return api(null,payload);
        sent.push(payload);
        throw new Error('offline');
    };
    const first = mount(section,{language:'en',api:transport});
    const second = mount(section,{language:'en',api:transport});
    first.target('two-tabs');
    second.target('two-tabs');
    first.display('en');
    await click('Fetch approved plans');
    await click('Register one training run');
    const id = sent[0].request_id;
    second.display('en');
    await click('Fetch approved plans');
    await click('Register one training run');
    mount(section,{language:'en',api:transport}).target('two-tabs');
    await new Promise(resolve=>setImmediate(resolve));
    assert.equal(sent.length,4);
    for (const item of sent.slice(1)) assert.deepEqual(item,{host:'two-tabs',request_id:id,lookup:true});
});

require('node:test').test('A definitive input rejection allows correction without a manual reset', async()=>{
    const sent = [];
    const panel = mount(section,{language:'en',api:async(_,payload)=>{
        if (payload.operation === 'training.catalog') return api(null,payload);
        sent.push(payload);
        return {request_id:payload.request_id,status:'invalid',reason:'Invalid reference'};
    }});
    panel.target('invalid-reference');
    await click('Fetch approved plans');
    await click('Register one training run');
    assert.ok(content.find('Invalid reference'));
    assert.ok(!content.find('Mark as handled manually'));
    await click('Register one training run');
    assert.deepEqual(sent.map(item=>item.operation),['training.submit','training.submit']);
    assert.notEqual(sent[0].request_id,sent[1].request_id);
});

require('node:test').test('An inconsistent receipt cannot release the pending submission', async()=>{
    const sent = [];
    const panel = mount(section,{language:'en',api:async(_,payload)=>{
        sent.push(payload);
        if (payload.operation === 'training.catalog') return api(null,payload);
        return {request_id:payload.request_id,receipt:{id:'other',state:'succeeded',
            result:{code:'training_registered'}}};
    }});
    panel.target('mismatched-receipt');
    await click('Fetch approved plans');
    await click('Register one training run');
    const id = sent[1].request_id;
    assert.deepEqual(sent[2],{host:'mismatched-receipt',request_id:id,lookup:true});
    const pending = JSON.parse(storage.get('learndl-research-pending:mismatched-receipt'));
    assert.equal(pending.id,id);
    assert.ok(pending.checked);
    assert.match(pending.reason,/different request ID/);
    await click('Register one training run');
    assert.deepEqual(sent[3],sent[2]);
    assert.equal(sent.filter(item=>item.operation === 'training.submit').length,1);
});
