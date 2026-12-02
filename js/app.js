(() => {
  "use strict";
  const C = window.CANTEEN_RUSH_CONFIG;
  const $ = id => document.getElementById(id);
  const state = {
    audioContext: null, stream: null, source: null, processor: null,
    samples: new Float32Array(Math.round(C.sampleRate * C.windowSeconds)),
    writeIndex: 0, filled: 0, lastInference: 0, running: false,
    session: null, labels: [], latest: null, mode: "game",
    game: { active:false, score:0, combo:0, mistakes:0, order:null, patience:3, patienceMax:3, lastTick:0, level:0 }
  };

  const GAME_MENU = [
    { label:"com_tam", spoken:"Cơm tấm", emoji:"🍱", inMenu:true },
    { label:"bun_bo", spoken:"Bún bò", emoji:"🍜", inMenu:true },
    { label:"tra_sua", spoken:"Trà sữa", emoji:"🧋", inMenu:true }
  ];
  const OUTSIDE_MENU = [
    { label:"pho", spoken:"Phở bò", emoji:"🍲", inMenu:false },
    { label:"banh_mi", spoken:"Bánh mì", emoji:"🥖", inMenu:false },
    { label:"ca_phe", spoken:"Cà phê sữa", emoji:"☕", inMenu:false },
    { label:"bun_rieu", spoken:"Bún riêu", emoji:"🍲", inMenu:false }
  ];

  function setText(id, value) { const el=$(id); if(el) el.textContent=value; }
  function setModelMessage(message) { setText("modelMessage", message); }
  function updateMicUI(on) {
    setText("micState", on ? "MIC LIVE" : "MIC OFF");
    const orb=$("micOrb"); if(orb) orb.classList.toggle("listening",on);
    setText("testStatus", on ? "MICROPHONE ACTIVE" : (state.session ? "MODEL READY" : "MODEL NOT LOADED"));
    const button=$("enableMic"); if(button) button.textContent=on?"MICROPHONE ĐANG BẬT":"BẬT MICROPHONE";
    const testButton=$("testMic"); if(testButton) testButton.textContent=on?"MICROPHONE ĐANG BẬT":"🎙 BẬT MICROPHONE";
  }

  function readLabels(data) {
    if(Array.isArray(data)) return data.map(x => typeof x==="string" ? x : (x.label || x.name));
    if(data && Array.isArray(data.labels)) return data.labels;
    if(data && typeof data==="object") return Object.keys(data).sort((a,b)=>Number(a)-Number(b)).map(k=>data[k]);
    throw new Error("labels.json không đúng định dạng. Hãy dùng mảng chuỗi hoặc {labels:[...]}.");
  }

  async function loadModel() {
    if(!window.ort) throw new Error("Không tải được ONNX Runtime Web. Kiểm tra kết nối mạng hoặc thư viện ort.min.js.");
    setText("modelStatus","LOADING...");
    setModelMessage("Đang tải mô hình và labels vào trình duyệt...");
    try {
      ort.env.wasm.numThreads=1;
      ort.env.wasm.simd=true;
      ort.env.wasm.proxy=false;
      const [labelsResponse, session] = await Promise.all([
        fetch(C.labelsUrl),
        ort.InferenceSession.create(C.modelUrl,{executionProviders:["wasm"]})
      ]);
      if(!labelsResponse.ok) throw new Error(`Không tải được labels.json (${labelsResponse.status}).`);
      state.labels=readLabels(await labelsResponse.json());
      state.session=session;
      setText("modelStatus","MODEL READY");
      setModelMessage(`Đã nạp ONNX · ${state.labels.length} lớp · ${session.inputNames[0]} → ${session.outputNames[0]}`);
      setText("testStatus","MODEL READY");
      renderProbabilities(new Array(state.labels.length).fill(0));
      return session;
    } catch(err) {
      setText("modelStatus","LOAD FAILED");
      setModelMessage(err.message);
      setText("testStatus","MODEL LOAD FAILED");
      throw err;
    }
  }

  // Linear interpolation from the browser AudioContext sample rate to 16 kHz.
  function resampleLinear(input, inputRate, outputRate) {
    if(inputRate===outputRate) return input;
    const ratio=inputRate/outputRate, length=Math.floor(input.length/ratio);
    const output=new Float32Array(length);
    for(let i=0;i<length;i++){
      const pos=i*ratio, left=Math.floor(pos), right=Math.min(left+1,input.length-1), frac=pos-left;
      output[i]=input[left]*(1-frac)+input[right]*frac;
    }
    return output;
  }

  function appendSamples(samples) {
    for(let i=0;i<samples.length;i++){
      state.samples[state.writeIndex]=samples[i];
      state.writeIndex=(state.writeIndex+1)%state.samples.length;
      state.filled=Math.min(state.filled+1,state.samples.length);
    }
  }
  function getWindow() {
    const out=new Float32Array(state.samples.length);
    if(state.filled<out.length) return null;
    for(let i=0;i<out.length;i++) out[i]=state.samples[(state.writeIndex+i)%state.samples.length];
    return out;
  }
  function rms(samples) {
    let sum=0; for(let i=0;i<samples.length;i++) sum+=samples[i]*samples[i];
    return Math.sqrt(sum/samples.length);
  }

  // Small radix-2 FFT used for STFT feature extraction.
  function fft(re, im) {
    const n=re.length;
    for(let i=1,j=0;i<n;i++){
      let bit=n>>1; for(;j&bit;bit>>=1) j^=bit; j^=bit;
      if(i<j){[re[i],re[j]]=[re[j],re[i]];[im[i],im[j]]=[im[j],im[i]];}
    }
    for(let len=2;len<=n;len<<=1){
      const angle=-2*Math.PI/len, wr0=Math.cos(angle), wi0=Math.sin(angle);
      for(let i=0;i<n;i+=len){
        let wr=1,wi=0;
        for(let j=0;j<len/2;j++){
          const u=i+j,v=i+j+len/2;
          const vr=re[v]*wr-im[v]*wi, vi=re[v]*wi+im[v]*wr;
          re[v]=re[u]-vr; im[v]=im[u]-vi; re[u]+=vr; im[u]+=vi;
          const nextWr=wr*wr0-wi*wi0; wi=wr*wi0+wi*wr0; wr=nextWr;
        }
      }
    }
  }
  const hzToMel = hz => 2595*Math.log10(1+hz/700);
  const melToHz = mel => 700*(Math.pow(10,mel/2595)-1);
  let melFilters=null;
  function buildMelFilters() {
    if(melFilters) return melFilters;
    const nBins=C.nFft/2+1, minMel=hzToMel(C.minFrequency), maxMel=hzToMel(C.maxFrequency);
    const points=Array.from({length:C.melBands+2},(_,i)=>melToHz(minMel+(maxMel-minMel)*i/(C.melBands+1)));
    melFilters=[];
    for(let m=0;m<C.melBands;m++){
      const left=points[m], center=points[m+1], right=points[m+2], weights=new Float32Array(nBins);
      for(let k=0;k<nBins;k++){
        const hz=k*C.sampleRate/C.nFft;
        weights[k]=hz<left||hz>right?0:(hz<=center?(hz-left)/(center-left):(right-hz)/(right-center));
      }
      melFilters.push(weights);
    }
    return melFilters;
  }
  function logMel(wave) {
    const frames=Math.floor((wave.length-C.nFft)/C.hopLength)+1;
    const filters=buildMelFilters(), features=new Float32Array(C.melBands*frames);
    const re=new Float64Array(C.nFft), im=new Float64Array(C.nFft);
    const window=new Float32Array(C.winLength);
    for(let i=0;i<C.winLength;i++) window[i]=0.5-0.5*Math.cos(2*Math.PI*i/(C.winLength-1));
    for(let frame=0;frame<frames;frame++){
      re.fill(0); im.fill(0);
      const start=frame*C.hopLength;
      for(let i=0;i<C.winLength;i++) re[i]=wave[start+i]*window[i];
      fft(re,im);
      const power=new Float32Array(C.nFft/2+1);
      for(let k=0;k<power.length;k++) power[k]=(re[k]*re[k]+im[k]*im[k])/C.nFft;
      for(let m=0;m<C.melBands;m++){
        let energy=0; const filter=filters[m];
        for(let k=0;k<power.length;k++) energy+=power[k]*filter[k];
        features[m*frames+frame]=Math.log(Math.max(energy,1e-10));
      }
    }
    // Per-example instance normalization.
    let mean=0; for(const v of features) mean+=v; mean/=features.length;
    let variance=0; for(const v of features) variance+=(v-mean)*(v-mean); variance/=features.length;
    const std=Math.sqrt(variance+1e-5);
    for(let i=0;i<features.length;i++) features[i]=(features[i]-mean)/std;
    return {data:features,frames};
  }

  async function infer(samples) {
    if(!state.session) return null;
    const inputName=state.session.inputNames[0];
    let tensor;
    if(C.inputType==="raw_audio"){
      tensor=new ort.Tensor("float32",samples,[1,samples.length]);
    } else {
      const mel=logMel(samples);
      tensor=new ort.Tensor("float32",mel.data,[1,1,C.melBands,mel.frames]);
    }
    const output=await state.session.run({[inputName]:tensor});
    const out=output[state.session.outputNames[0]].data;
    const values=Array.from(out);
    // Softmax is applied only if the exported output does not already sum to ~1.
    const sum=values.reduce((a,b)=>a+b,0);
    let probs=values;
    if(values.some(v=>v<0||v>1)||Math.abs(sum-1)>0.03){
      const max=Math.max(...values), exps=values.map(v=>Math.exp(v-max)), total=exps.reduce((a,b)=>a+b,0);
      probs=exps.map(v=>v/total);
    }
    return probs;
  }

  function renderProbabilities(probs) {
    const container=$("probabilityList"); if(!container) return;
    container.innerHTML="";
    state.labels.forEach((label,i)=>{
      const p=Math.max(0,Math.min(1,probs[i]||0));
      const row=document.createElement("div"); row.className="prob-row";
      const name=document.createElement("span"); name.textContent=label;
      const track=document.createElement("div"); const bar=document.createElement("i"); bar.style.width=(p*100)+"%"; track.appendChild(bar);
      const value=document.createElement("b"); value.textContent=(p*100).toFixed(1)+"%";
      row.append(name,track,value); container.appendChild(row);
    });
  }

  function updateDetection(probs) {
    const bestIndex=probs.indexOf(Math.max(...probs));
    const label=state.labels[bestIndex], confidence=probs[bestIndex]||0;
    state.latest={label,confidence,probs};
    setText("lastLabel",label||"—");
    setText("lastConfidence",`${(confidence*100).toFixed(1)}% confidence`);
    renderProbabilities(probs);
    if(confidence>=C.confidenceThreshold && label!==C.noiseLabel) handleGameDetection(label,confidence);
  }

  function chooseOrder() {
    const g=state.game;
    const outside=g.score>=20 && Math.random()<0.30;
    const pool=outside?OUTSIDE_MENU:GAME_MENU;
    return pool[Math.floor(Math.random()*pool.length)];
  }
  function startGame() {
    if(!state.running){setText("gameMessage","Hãy bật microphone trước khi bắt đầu.");return;}
    const g=state.game;
    Object.assign(g,{active:true,score:0,combo:0,mistakes:0,level:0});
    setText("score","000");setText("combo","x0");setText("mistakes","0 / 3");
    setText("gameState","SHIFT IN PROGRESS");setText("gameMessage","Ca làm bắt đầu! Hãy hô đúng món khách yêu cầu.");
    $("startGame").disabled=true;$("endGame").disabled=false;
    nextOrder();
    requestAnimationFrame(gameTick);
  }
  function nextOrder() {
    const g=state.game;if(!g.active)return;
    g.order=chooseOrder();
    g.patienceMax=Math.max(1.5,3-Math.floor(g.score/40)*0.2);
    g.patience=g.patienceMax;g.lastTick=performance.now();
    setText("customerAvatar",["🧑🏻","👩🏻","🧔🏻","👩🏽"][Math.floor(Math.random()*4)]);
    setText("orderText",g.order.spoken+"!");
    setText("orderHint",g.order.inMenu?"MÓN CÓ TRONG THỰC ĐƠN":"MÓN NGOÀI THỰC ĐƠN · HÃY TỪ CHỐI");
    updatePatience();
  }
  function updatePatience() {
    const g=state.game;
    const pct=Math.max(0,g.patience/g.patienceMax*100);
    $("gamePatience").style.width=pct+"%";
    $("gamePatience").style.background=pct<30?"#ff5b4d":"#a3e635";
    setText("patienceTime",g.patience.toFixed(1)+"s");
  }
  function gameTick(now) {
    const g=state.game;if(!g.active)return;
    const dt=Math.min(.1,(now-g.lastTick)/1000);g.lastTick=now;g.patience-=dt;
    updatePatience();
    if(g.patience<=0) failOrder("Khách hết kiên nhẫn! Đơn bị bỏ lỡ.");
    if(g.active) requestAnimationFrame(gameTick);
  }
  function failOrder(message) {
    const g=state.game;g.order=null;g.combo=0;g.mistakes++;
    setText("combo","x0");setText("mistakes",`${g.mistakes} / 3`);setText("gameMessage",message);
    if(g.mistakes>=3){endGame(true);return;}
    setTimeout(()=>{if(g.active)nextOrder();},650);
  }
  function handleGameDetection(label,confidence) {
    const g=state.game;if(!g.active||!g.order)return;
    if(label===g.order.label || (!g.order.inMenu&&label===C.rejectLabel)){
      g.combo++;g.score+=10+g.combo*2;
      setText("score",String(g.score).padStart(3,"0"));setText("combo","x"+g.combo);
      setText("gameMessage",`Chính xác! ${g.order.inMenu?"Đã nhận đơn":"Đã từ chối món ngoài menu"} · ${(confidence*100).toFixed(1)}%`);
      g.order=null;setTimeout(()=>{if(g.active)nextOrder();},500);
    } else if(label===C.rejectLabel || GAME_MENU.some(x=>x.label===label)){
      failOrder("Chưa đúng yêu cầu của khách. Mất combo!");
    }
  }
  function endGame(gameOver=false) {
    const g=state.game;g.active=false;
    setText("gameState",gameOver?"GAME OVER":"SHIFT FINISHED");
    setText("gameMessage",`${gameOver?"Hết 3 lượt vi phạm":"Bạn đã kết thúc ca làm"} · Tổng điểm: ${g.score}`);
    $("startGame").disabled=false;$("endGame").disabled=true;
  }

  async function startMicrophone() {
    if(state.running)return;
    if(!navigator.mediaDevices?.getUserMedia){setText("gameMessage","Trình duyệt không hỗ trợ microphone hoặc trang chưa chạy HTTPS.");return;}
    try{
      if(!state.session) await loadModel();
      state.stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:false,noiseSuppression:false,autoGainControl:false},video:false});
      state.audioContext=new (window.AudioContext||window.webkitAudioContext)();
      await state.audioContext.resume();
      state.source=state.audioContext.createMediaStreamSource(state.stream);
      state.processor=state.audioContext.createScriptProcessor(4096,1,1);
      state.samples.fill(0);state.writeIndex=0;state.filled=0;state.lastInference=0;state.running=true;
      state.processor.onaudioprocess=async event=>{
        if(!state.running)return;
        const input=event.inputBuffer.getChannelData(0);
        appendSamples(resampleLinear(input,state.audioContext.sampleRate,C.sampleRate));
        const level=rms(input);
        setText("rmsValue",level.toFixed(3));
        $("rmsBar").style.width=Math.min(100,level*2500)+"%";
        $("micOrb").classList.toggle("listening",level>C.rmsThreshold);
        const now=performance.now();
        if(now-state.lastInference<C.inferenceEveryMs||state.filled<state.samples.length)return;
        state.lastInference=now;
        const windowSamples=getWindow();
        if(!windowSamples)return;
        if(rms(windowSamples)<C.rmsThreshold)return;
        try{
          const probs=await infer(windowSamples);
          if(probs)updateDetection(probs);
        }catch(err){console.error("Inference error:",err);setText("gameMessage","Lỗi inference: "+err.message);}
      };
      state.source.connect(state.processor);
      state.processor.connect(state.audioContext.destination);
      updateMicUI(true);
      setText("gameMessage","Microphone đã bật. Nhấn “Bắt đầu chơi” để nhận khách.");
      setModelMessage("Model đang chạy trên thiết bị bằng ONNX Runtime Web / WASM.");
    }catch(err){
      state.running=false;
      const msg=err.name==="NotAllowedError"?"Bạn chưa cấp quyền microphone. Hãy cho phép trong trình duyệt.":err.message;
      setText("gameMessage","Không thể bật microphone: "+msg);
      setModelMessage(msg);
    }
  }
  function stopMicrophone() {
    state.running=false;
    if(state.processor){state.processor.disconnect();state.processor.onaudioprocess=null;state.processor=null;}
    if(state.source){state.source.disconnect();state.source=null;}
    if(state.stream){state.stream.getTracks().forEach(t=>t.stop());state.stream=null;}
    if(state.audioContext){state.audioContext.close();state.audioContext=null;}
    updateMicUI(false);
    if(state.game.active)endGame(false);
  }

  function setupTabs() {
    document.querySelectorAll(".mode-tab").forEach(tab=>tab.addEventListener("click",()=>{
      const mode=tab.dataset.mode;state.mode=mode;
      document.querySelectorAll(".mode-tab").forEach(t=>{const active=t===tab;t.classList.toggle("active",active);t.setAttribute("aria-selected",String(active));});
      $("gameMode").hidden=mode!=="game";$("gameMode").classList.toggle("active",mode==="game");
      $("testMode").hidden=mode!=="test";$("testMode").classList.toggle("active",mode==="test");
    }));
  }
  function setupNav() {
    const toggle=$("menuToggle"),nav=$("nav");
    toggle.addEventListener("click",()=>nav.classList.toggle("open"));
    nav.querySelectorAll("a").forEach(a=>a.addEventListener("click",()=>nav.classList.remove("open")));
  }

  $("enableMic").addEventListener("click",startMicrophone);
  $("testMic").addEventListener("click",startMicrophone);
  $("startGame").addEventListener("click",startGame);
  $("endGame").addEventListener("click",()=>endGame(false));
  setupTabs();setupNav();
  window.addEventListener("beforeunload",stopMicrophone);
  // Try loading the model on page load so the test panel can show readiness.
  loadModel().catch(err=>console.warn("Model not ready yet:",err.message));
})();