const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const context = {document:{addEventListener(){}}};
vm.runInNewContext(fs.readFileSync('webapp/static/app.js', 'utf8') +
  '\nthis.app={state,syncPlayback,reviseTurn,buildTxt,buildJson,buildVtt,buildSrt,buildHtml}',context);
const {state,syncPlayback,reviseTurn,...exportsForClip}=context.app;
const words = [0,.1,.18].map((start,i)=>({start,end:start+.08,text:'w'+i}));
test('each rapid word wins at its onset in both directions',()=>{
  const nodes = words.map(w=>({...w,el:{classList:{add(){},remove(){}}}}));
  Object.assign(state,{phase:'result',follow:false,result:{turns:[{start:0,end:.26,words}]},
    player:{isConnected:true},turnWords:[nodes]});
  for(const i of [0,1,2,1,0]){
    state.player.currentTime=words[i].start;
    syncPlayback();
    assert.equal(state.activeWordEl,nodes[i].el);
  }
});
test('edit, split, reassign and merge update every export without moving words',()=>{
  state.result={filename:'clip.mp4',duration:1,lang:'en',words:3,speakers:[{index:0},{index:1}],turns:[{words}]};
  state.names={1:'Player'};state.colors={0:'#abc',1:'#def'};
  reviseTurn(state.result,0,['one','corrected','three'],1,1,false);
  assert.equal(state.result.speakers[1].turns,2);
  reviseTurn(state.result,0,['one'],1,0,true);
  assert.equal(state.result.turns[0].words[1].start,.1);
  for(const build of Object.values(exportsForClip)){
    const text=build();assert.match(text,/corrected/);assert.match(text,/Player/);
  }
});
