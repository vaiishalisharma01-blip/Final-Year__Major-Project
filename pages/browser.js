/* CropSense browser inference; all image processing takes place locally. */
(function (root) {
  'use strict';
  const weather = {Mumbai:[30,75],Delhi:[28,55],Bengaluru:[24,65],Hyderabad:[28,60],Ahmedabad:[32,50],Chennai:[31,72],Kolkata:[29,78],Pune:[26,62],Jaipur:[30,48],Lucknow:[27,60],Kanpur:[28,58],Nagpur:[30,55],Indore:[27,58],Bhopal:[27,60],Patna:[28,68],Ludhiana:[25,55],Agra:[29,52],Varanasi:[28,62],Nashik:[26,60],Coimbatore:[27,68]};
  const cache = {};
  async function json(file) {
    if (!cache[file]) cache[file]=fetch('./'+file).then(r=>{if(!r.ok)throw Error('Could not load '+file);return r.json()}).catch(e=>{delete cache[file];throw e});
    return cache[file];
  }
  const wrap = async fn => ({json: async()=>{try{return await fn()}catch(e){return {error:e.message || 'Unable to complete request.'}}}});
  function numeric(form,key,max=Infinity) {
    const val=form.get(key), x=Number(val);
    if(val===null || !String(val).trim() || !Number.isFinite(x)|| x<0 || x>max) throw Error('Enter a valid '+key+' value.');
    return x;
  }
  function forestPredict(model, input) {
    const votes=model.classes.map(()=>0);
    for(const [left,right,feature,threshold,values] of model.trees) {
      let n=0;
      while(left[n]!==-1) n=Math.fround(input[feature[n]])<=threshold[n]?left[n]:right[n];
      values[n].forEach((v,i)=>votes[i]+=v);
    }
    return model.classes[votes.indexOf(Math.max(...votes))];
  }
  function fertilizerPredict(data, form) {
    const crop=form.get('crop'), ideal=data.crops[crop];
    if(!ideal)throw Error('Select a supported crop.');
    const diff=ideal.map((target,i)=> target-numeric(form,['nitrogen','phosphorus','potassium'][i]));
    const idx=diff.reduce((best,v,i)=>Math.abs(v)>Math.abs(diff[best])?i:best,0);
    if(diff.every(x=>x===0))return '<h2>Balanced N/P/K</h2><ol><li><strong>Maintain soil health:</strong> Your entered values match the reference targets. Confirm with a soil test before applying fertilizer.</li></ol>';
    const key=['N','P','K'][idx]+(diff[idx]<0?'High':'low');
    return data.advice[key];
  }
  let sessionPromise;
  async function diseaseSession(){
    if(!sessionPromise)sessionPromise=(async()=>{
      const ort=await import('./vendor/ort.wasm.min.mjs');
      ort.env.wasm.numThreads=1;
      ort.env.wasm.wasmPaths=new URL('./vendor/',location.href).href;
      return [ort,await ort.InferenceSession.create('./disease.onnx',{executionProviders:['wasm']})];
    })().catch(e=>{sessionPromise=null;throw e});
    return sessionPromise;
  }
  root.CropSense = {
    forestPredict, fertilizerPredict,
    crop: ({body:f})=>wrap(async()=>{
      const city=f.get('city'); if(!weather[city])throw Error('Select a city.');
      const values=[numeric(f,'nitrogen'),numeric(f,'phosphorus'),numeric(f,'potassium'),...weather[city],numeric(f,'ph-level',14),numeric(f,'rainfall')];
      return {prediction:forestPredict(await json('forest.json'),values)};
    }),
    fertilizer: ({body:f})=>wrap(async()=>({prediction:fertilizerPredict(await json('fertilizer.json'),f)})),
    disease: ({body:f})=>wrap(async()=>{
      const file=f.get('image');
      if(!file || !file.type.startsWith('image/') || file.size>10*1024*1024)throw Error('Choose an image under 10 MB.');
      const bitmap=await createImageBitmap(file);
      const canvas=document.createElement('canvas');canvas.width=canvas.height=256;
      const ctx=canvas.getContext('2d',{willReadFrequently:true});
      ctx.drawImage(bitmap,0,0,256,256);bitmap.close();
      const rgba=ctx.getImageData(0,0,256,256).data, pixels=new Float32Array(3*256*256);
      for(let i=0;i<65536;i++)for(let c=0;c<3;c++)pixels[c*65536+i]=rgba[i*4+c]/255;
      const [ort,session]=await diseaseSession();
      const result=await session.run({image:new ort.Tensor('float32',pixels,[1,3,256,256])});
      const logits=result.logits.data, labels=await json('classes.json');
      let best=0;for(let i=1;i<logits.length;i++)if(logits[i]>logits[best])best=i;
      return {result:labels[best]};
    })
  };
})(globalThis);
