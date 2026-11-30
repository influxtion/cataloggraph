import {auditBridges} from './group-audit.js';
self.onmessage=({data})=>{
 try{
  const start=performance.now();
  const bridges=auditBridges(data.records,data.decisions,data.edges,data.scores,data.fastScores);
  postMessage({bridges,milliseconds:performance.now()-start});
 }catch(error){postMessage({error:error.message});}
};
