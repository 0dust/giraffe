// Mount an exported report.html in Node: its own import-map modules, its embedded
// payload and the tests/ui_dom.mjs DOM stub. Nothing is loaded from the network or
// from src/: the modules under test are exactly the data: URLs in the file.
import fs from 'node:fs';
import {registerHooks} from 'node:module';
import {browserDOM} from './ui_dom.mjs';

const mapped=new Map();
registerHooks({resolve(specifier,context,next){
  const url=mapped.get(specifier);
  return url?{url,shortCircuit:true}:next(specifier,context);
}});

export function exportParts(html) {
  const imports=JSON.parse(html.match(/<script type="importmap">([\s\S]*?)<\/script>/)[1]).imports;
  const text=html.match(/<script type="application\/json" id="giraffe-report">([\s\S]*?)<\/script>/)[1];
  return {imports,text};
}

export async function mountExport(path,{hash='',clipboard=true,edit=null}={}) {
  const html=fs.readFileSync(path,'utf8');
  const {imports,text}=exportParts(html);
  // A data: URL module resolves bare specifiers through this hook, as the browser does through the import map.
  for(const [name,url] of Object.entries(imports))mapped.set(name,url);
  const listeners={},windowListeners={},timers=[],copied=[];
  const document=browserDOM(listeners);
  const location={hash};
  const window={location,history:{replaceState:(_,__,next)=>{location.hash=next;}},innerWidth:1280,innerHeight:900,scrollY:0,
    setTimeout:(fn,ms)=>{timers.push(fn);return timers.length;},clearTimeout:()=>{},addEventListener:(kind,fn)=>{windowListeners[kind]=fn;},
    navigator:{clipboard:clipboard?{writeText:async text=>{copied.push(text);}}:{writeText:async()=>{throw Error('denied');}}},getSelection:()=>null,scrollTo(){}};
  document.createRange=()=>null;
  const {mountReport,readPayload}=await import(imports['giraffe:report-view']);
  const payload=await readPayload(text);
  edit?.(payload);
  const mounted=mountReport(payload,{document,window});
  const settle=async()=>{for(let i=0;i<5;i++)await new Promise(resolve=>setImmediate(resolve));};
  await settle();
  const fire=async(kind,target,extra={})=>{listeners[kind]?.({target,preventDefault(){},key:extra.key,...extra});await settle();};
  return {html,payload,document,window,listeners,windowListeners,location,copied,mounted,settle,fire,
    $:selector=>document.querySelector(selector),$$:selector=>document.querySelectorAll(selector)};
}
