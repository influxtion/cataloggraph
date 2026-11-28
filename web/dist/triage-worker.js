import {rankCheap} from './triage.js';
self.onmessage=async({data})=>{
 try{
  const response=await fetch('./gate.json');if(!response.ok)throw Error('Quick ranking model is unavailable.');
  const model=await response.json(),start=performance.now();
  const scores=rankCheap(data.records,data.edges,model,progress=>postMessage({progress}));
  postMessage({scores,milliseconds:performance.now()-start,version:model.version});
 }catch(error){postMessage({error:error.message});}
};
