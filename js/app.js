(() => {
  "use strict";
  const C = window.CANTEEN_RUSH_CONFIG;
  const $ = id => document.getElementById(id);

  // ===== Cấu hình lấy từ config.js (một nguồn duy nhất) =====
  if (!C || !C.vad || !C.micFx) {
    throw new Error("CANTEEN_RUSH_CONFIG thiếu vad hoặc micFx. Hãy dùng config.js mới.");
  }
  const VAD = C.vad;
  // Thêm ?fx=off vào địa chỉ trang để thử tắt cả ba bộ xử lý mic mà không cần sửa config.
  const MIC_FX = new URLSearchParams(location.search).get("fx") === "off"
    ? { echoCancellation: false, noiseSuppression: false, autoGainControl: false }
    : C.micFx;
  // Chế độ nhấn để nói là mặc định. Đặt pushToTalk:false trong config, hoặc mở trang
  // với ?vad=auto để dùng VAD tự động như trước.
  const PTT = C.pushToTalk !== false && new URLSearchParams(location.search).get("vad") !== "auto";

  const state = {
    audioContext: null, stream: null, source: null, processor: null, filter: null, // Bộ lọc High-pass 120 Hz đồng bộ với Python
    preRoll: new Float32Array(Math.round(C.sampleRate * VAD.preRollSeconds)),
    preRollWriteIndex: 0, preRollFilled: 0,
    utterBuf: new Float32Array(Math.round(C.sampleRate * (VAD.maxUtteranceDuration + 0.5))),
    utterLen: 0,
    utteranceActive: false,
    silenceSamples: 0, inferenceBusy: false,
    pendingUtterances: [], running: false, starting: false,
    lastGameAction: 0,
    session: null, labels: [], latest: null, mode: "game",
    game: { active: false, score: 0, combo: 0, mistakes: 0, order: null, patience: 3, patienceMax: 3, lastTick: 0, level: 0 },
    orderVersion: 0,
    utteranceOrderVersion: 0,
    microphoneVersion: 0,
    rafId: 0,
    pttActive: false, pttTail: 0,
    lastWindow: null
  };

  const GAME_MENU = [
    { label: "banh_mi", spoken: "Bánh mì", img: "images/banh_mi.jpg", inMenu: true },
    { label: "bun_cha", spoken: "Bún chả", img: "images/bun_cha.jpg", inMenu: true },
    { label: "coca", spoken: "Coca", img: "images/coca.jpg", inMenu: true },
    { label: "com_tam", spoken: "Cơm tấm", img: "images/com_tam.jpg", inMenu: true },
    { label: "ga_ran", spoken: "Gà rán", img: "images/ga_ran.jpg", inMenu: true },
    { label: "goi_cuon", spoken: "Gỏi cuốn", img: "images/goi_cuon.jpg", inMenu: true },
    { label: "mien_ga", spoken: "Miến gà", img: "images/mien_ga.jpg", inMenu: true },
    { label: "nem_ran", spoken: "Nem rán", img: "images/nem_ran.jpg", inMenu: true },
    { label: "tra_da", spoken: "Trà đá", img: "images/tra_da.jpg", inMenu: true }
  ];

  const OUTSIDE_MENU = [
    { label: "pho", spoken: "Phở bò", img: "images/pho.jpg", inMenu: false },
    { label: "ca_phe", spoken: "Cà phê sữa", img: "images/ca_phe.jpg", inMenu: false },
    { label: "bun_rieu", spoken: "Bún riêu", img: "images/bun_rieu.jpg", inMenu: false },
    { label: "hu_tieu", spoken: "Hủ tiếu", img: "images/hu_tieu.jpg", inMenu: false },
    { label: "banh_xeo", spoken: "Bánh xèo", img: "images/banh_xeo.jpg", inMenu: false },
    { label: "pepsi", spoken: "Pepsi", img: "images/pepsi.jpg", inMenu: true }
  ];
  let isDoubleOrderMode = true;

  const FOOD_MAP = Object.fromEntries(
    [...GAME_MENU, ...OUTSIDE_MENU].map(item => [item.label, item])
  );

  function getFoodDisplay(label) {
    if (label === C.rejectLabel) return { img: "images/khong_co.jpg", name: "Không có!" };
    if (label === C.unknownLabel) return { img: "images/unknown.jpg", name: "Từ lạ" };
    const item = FOOD_MAP[label];
    return item ? { img: item.img, name: item.spoken } : { img: "images/default.jpg", name: label };
  }

  function setText(id, value) { const el = $(id); if (el) el.textContent = value; }
  function setModelMessage(message) { setText("modelMessage", message); }
  function setGameFeedback(message, status = "info") {
    const element = $("gameMessage");
    if (!element) return;
    element.textContent = message;
    element.classList.remove("is-correct", "is-wrong", "is-info");
    element.classList.add(`is-${status}`);
  }
  function updateMicUI(on) {
    setText("micState", on ? "MIC LIVE" : "MIC OFF");
    const orb = $("micOrb"); if (orb) orb.classList.toggle("listening", on);
    setText("testStatus", on ? "MICROPHONE ACTIVE" : (state.session ? "MODEL READY" : "MODEL NOT LOADED"));
    const button = $("enableMic"); if (button) button.textContent = on ? "MICROPHONE ĐANG BẬT" : "BẬT MICROPHONE";
    const testButton = $("testMic"); if (testButton) testButton.textContent = on ? "MICROPHONE ĐANG BẬT" : "🎙 BẬT MICROPHONE";
    refreshPttLabel();
  }

  function readLabels(data) {
    if (Array.isArray(data)) return data.map(x => typeof x === "string" ? x : (x.label || x.name));
    if (data && Array.isArray(data.labels)) return data.labels;
    if (data && typeof data === "object") return Object.keys(data).sort((a, b) => Number(a) - Number(b)).map(k => data[k]);
    throw new Error("labels.json không đúng định dạng. Hãy dùng mảng chuỗi hoặc {labels:[...]}.");
  }

  async function loadModel() {
    if (!window.ort) throw new Error("Không tải được ONNX Runtime Web. Kiểm tra kết nối mạng hoặc thư viện ort.min.js.");
    setText("modelStatus", "LOADING...");
    setModelMessage("Đang tải mô hình và labels vào trình duyệt...");
    try {
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;
      ort.env.wasm.proxy = false;
      const [labelsResponse, session] = await Promise.all([
        fetch(C.labelsUrl),
        ort.InferenceSession.create(C.modelUrl, { executionProviders: ["wasm"] })
      ]);
      if (!labelsResponse.ok) throw new Error(`Không tải được labels.json (${labelsResponse.status}).`);

      state.labels = readLabels(await labelsResponse.json());

      const requiredLabels = [
        ...GAME_MENU.map(x => x.label),
        C.rejectLabel,
        C.unknownLabel
      ];
      const missingLabels = requiredLabels.filter(label => !state.labels.includes(label));
      if (missingLabels.length) {
        throw new Error("Thiếu labels trong labels.json: " + missingLabels.join(", "));
      }

      if (session.inputNames.length !== 1) {
        throw new Error("Model cần đúng một input waveform.");
      }

      state.session = session;

      setText("modelStatus", "MODEL READY");
      setModelMessage(`Đã nạp ONNX · ${state.labels.length} lớp · ${session.inputNames[0]} → ${session.outputNames[0]}`);
      setText("testStatus", "MODEL READY");
      renderProbabilities(new Array(state.labels.length).fill(0));
      return session;
    } catch (err) {
      setText("modelStatus", "LOAD FAILED");
      setModelMessage(err.message);
      setText("testStatus", "MODEL LOAD FAILED");
      throw err;
    }
  }

  // Chỉ dùng khi trình duyệt không cho tạo AudioContext 16 kHz.
  function resampleLinear(input, inputRate, outputRate) {
    if (inputRate === outputRate) return input;
    const ratio = inputRate / outputRate, length = Math.floor(input.length / ratio);
    const output = new Float32Array(length);
    for (let i = 0; i < length; i++) {
      const pos = i * ratio, left = Math.floor(pos), right = Math.min(left + 1, input.length - 1), frac = pos - left;
      output[i] = input[left] * (1 - frac) + input[right] * frac;
    }
    return output;
  }

  // Resample dạng stream có lọc thông thấp (windowed-sinc, cửa sổ Hann).
  // Giữ lại phần mẫu cuối của mỗi block để các block nối liền, không bị lỗi ở biên.
  function createResampler(inRate, outRate, halfTaps = 16) {
    if (inRate === outRate) return block => block;
    const ratio = inRate / outRate;
    const cutoff = (1 / ratio) * 0.94; // cắt ở khoảng 94% Nyquist của đầu ra, tính theo tần số đầu vào
    const span = halfTaps * Math.max(1, ratio);
    let hist = new Float32Array(0);
    let pos = 0;
    return block => {
      const buf = new Float32Array(hist.length + block.length);
      buf.set(hist);
      buf.set(block, hist.length);
      const out = [];
      while (pos + span + 1 < buf.length) {
        const lo = Math.max(0, Math.ceil(pos - span));
        const hi = Math.floor(pos + span);
        let sum = 0;
        for (let i = lo; i <= hi; i++) {
          const t = i - pos;
          const a = Math.PI * cutoff * t;
          const sinc = Math.abs(a) < 1e-8 ? 1 : Math.sin(a) / a;
          const win = 0.5 + 0.5 * Math.cos(Math.PI * t / span);
          sum += buf[i] * cutoff * sinc * win;
        }
        out.push(sum);
        pos += ratio;
      }
      const keepFrom = Math.max(0, Math.floor(pos - span) - 1);
      hist = buf.slice(keepFrom);
      pos -= keepFrom;
      return Float32Array.from(out);
    };
  }

  // ===== Pre-roll =====
  function clearPreRoll() {
    state.preRoll.fill(0);
    state.preRollWriteIndex = 0;
    state.preRollFilled = 0;
  }

  function appendPreRoll(samples) {
    for (let i = 0; i < samples.length; i++) {
      state.preRoll[state.preRollWriteIndex] = samples[i];
      state.preRollWriteIndex = (state.preRollWriteIndex + 1) % state.preRoll.length;
      state.preRollFilled = Math.min(state.preRollFilled + 1, state.preRoll.length);
    }
  }

  function getPreRoll() {
    const out = new Float32Array(state.preRollFilled);
    const start = (state.preRollWriteIndex - state.preRollFilled + state.preRoll.length) % state.preRoll.length;
    for (let i = 0; i < out.length; i++) {
      out[i] = state.preRoll[(start + i) % state.preRoll.length];
    }
    return out;
  }

  // ===== Bộ đệm câu nói (Float32Array cấp phát sẵn) =====
  function appendUtterance(samples) {
    const room = state.utterBuf.length - state.utterLen;
    const n = Math.min(samples.length, room);
    if (n <= 0) return;
    state.utterBuf.set(n === samples.length ? samples : samples.subarray(0, n), state.utterLen);
    state.utterLen += n;
  }

  function resetUtterance() {
    state.utterLen = 0;
    state.utteranceActive = false;
    state.silenceSamples = 0;
  }

  function finishUtterance(trimSilenceSamples) {
    if (trimSilenceSamples > 0) {
      state.utterLen = Math.max(0, state.utterLen - trimSilenceSamples);
    }
    let audio = state.utterBuf.slice(0, state.utterLen);
    if (PTT) audio = trimToSpeech(audio);
    resetUtterance();
    clearPreRoll();
    enqueueUtterance(audio);
  }

  // Một cửa sổ căn giữa, khớp với cách validate khi train.
  // Phần thiếu được đệm bằng nhiễu nhỏ tỉ lệ theo đỉnh (không dùng số 0).
  function getInferenceWindows(audio) {
    const size = Math.round(C.sampleRate * C.windowSeconds);

    if (audio.length >= size) {
      const s = Math.floor((audio.length - size) / 2);
      return [audio.slice(s, s + size)];
    }

    let peak = 1e-6;
    for (let i = 0; i < audio.length; i++)peak = Math.max(peak, Math.abs(audio[i]));
    const sigma = peak * 0.015;

    const out = new Float32Array(size);
    for (let i = 0; i < size; i++) {
      // xấp xỉ phân phối chuẩn bằng tổng 3 số ngẫu nhiên đều
      out[i] = (Math.random() + Math.random() + Math.random() - 1.5) * 2 * sigma;
    }
    out.set(audio, Math.floor((size - audio.length) / 2));
    return [out];
  }

  function averageProbabilities(results) {
    const count = results.length;
    const result = new Array(state.labels.length).fill(0);
    for (const probs of results) {
      for (let i = 0; i < probs.length; i++) {
        result[i] += probs[i] / count;
      }
    }
    return result;
  }

  function enqueueUtterance(audio) {
    const minSamples = Math.round(C.sampleRate * VAD.minSpeechDuration);
    if (audio.length < minSamples) return;

    state.pendingUtterances.push({
      audio,
      orderVersion: state.utteranceOrderVersion
    });
    processPendingUtterances();
  }

  async function processPendingUtterances() {
    if (state.inferenceBusy || !state.running) return;

    state.inferenceBusy = true;

    try {
      while (state.pendingUtterances.length > 0 && state.running) {
        const item = state.pendingUtterances.shift();

        // Đơn đã đổi (khách bỏ đi, sang đơn mới) thì không cần suy luận nữa.
        if (state.game.active && item.orderVersion !== state.orderVersion) continue;

        const windows = getInferenceWindows(item.audio);
        const results = [];
        const currentMicrophoneVersion = state.microphoneVersion;

        for (const windowSamples of windows) {
          if (!state.running || currentMicrophoneVersion !== state.microphoneVersion) break;
          state.lastWindow = windowSamples;
          const probs = await infer(windowSamples);
          if (probs) results.push(probs);
        }

        if (!state.running || currentMicrophoneVersion !== state.microphoneVersion || results.length === 0) continue;

        const finalProbs = averageProbabilities(results);
        if (!state.game.active || item.orderVersion === state.orderVersion) {
          updateDetection(finalProbs);
        }
      }
    } catch (err) {
      console.error("Inference error:", err);
      setGameFeedback("Lỗi inference: " + err.message, "wrong");
    } finally {
      state.inferenceBusy = false;

      if (state.running && state.pendingUtterances.length > 0) {
        processPendingUtterances();
      }
    }
  }

  function processAudioBlock(samples, level) {
    if (PTT) { processPttBlock(samples); return; }
    if (!state.utteranceActive) {
      if (level >= C.rmsThreshold) {
        state.utteranceActive = true;
        state.silenceSamples = 0;
        state.utteranceOrderVersion = state.orderVersion;

        state.utterLen = 0;
        appendUtterance(getPreRoll());
        appendUtterance(samples);
      } else {
        appendPreRoll(samples);
      }
      return;
    }

    appendUtterance(samples);

    if (level < C.rmsThreshold) {
      state.silenceSamples += samples.length;
    } else {
      state.silenceSamples = 0;
    }

    const maxUtteranceSamples = Math.round(C.sampleRate * VAD.maxUtteranceDuration);
    if (state.utterLen >= maxUtteranceSamples) {
      finishUtterance(0);
      return;
    }

    const silenceLimit = Math.round(C.sampleRate * VAD.silenceDuration);
    if (state.silenceSamples >= silenceLimit) {
      const trailingSamples = Math.round(C.sampleRate * VAD.trailingSilence);
      finishUtterance(Math.max(0, state.silenceSamples - trailingSamples));
    }
  }

  // ===== Nhấn để nói (push-to-talk) =====
  // Người chơi giữ nút (hoặc phím cách) khi nói, thả ra là gửi đi suy luận.
  // Không cần đoán lúc bắt đầu/kết thúc nên không bị tiếng ồn làm sai.
  function pttBegin() {
    if (!PTT || !state.running || state.pttActive) return;
    // Nếu câu trước vẫn đang chờ phần đuôi thì chốt nó trước khi bắt đầu câu mới.
    if (state.utteranceActive) finishUtterance(0);
    state.pttActive = true;
    state.pttTail = 0;
    state.utteranceActive = true;
    state.utterLen = 0;
    state.utteranceOrderVersion = state.orderVersion;
    appendUtterance(getPreRoll());
    setPttUI();
  }

  function pttEnd() {
    if (!state.pttActive) return;
    state.pttActive = false;
    // Thu thêm một đoạn đuôi ngắn phòng khi thả nút hơi sớm.
    state.pttTail = Math.round(C.sampleRate * ((C.ptt && C.ptt.tailSeconds) ?? 0.15));
    setPttUI();
  }

  function processPttBlock(samples) {
    if (!state.utteranceActive) { appendPreRoll(samples); return; }
    appendUtterance(samples);

    if (state.pttActive) {
      const maxSamples = Math.round(C.sampleRate * VAD.maxUtteranceDuration);
      if (state.utterLen >= maxSamples) {
        state.pttActive = false; // giữ quá lâu thì tự chốt
        setPttUI();
        finishUtterance(0);
      }
      return;
    }

    state.pttTail -= samples.length;
    if (state.pttTail <= 0) finishUtterance(0);
  }

  // Cắt khoảng lặng/ồn ở hai đầu theo năng lượng tương đối so với đỉnh,
  // để cụm nói nằm giữa cửa sổ đưa vào model.
  function trimToSpeech(audio) {
    const frame = Math.round(C.sampleRate * 0.01);
    const n = Math.floor(audio.length / frame);
    if (n < 3) return audio;
    const e = new Float32Array(n);
    let peak = 0;
    for (let f = 0; f < n; f++) {
      let s = 0;
      for (let i = f * frame; i < (f + 1) * frame; i++)s += audio[i] * audio[i];
      e[f] = Math.sqrt(s / frame);
      if (e[f] > peak) peak = e[f];
    }
    const thr = peak * ((C.ptt && C.ptt.trimRatio) ?? 0.15);
    let a = 0, b = n - 1;
    while (a < n && e[a] < thr) a++;
    while (b > a && e[b] < thr) b--;
    const pad = Math.round(C.sampleRate * 0.1);
    const start = Math.max(0, a * frame - pad);
    const end = Math.min(audio.length, (b + 1) * frame + pad);
    return audio.slice(start, end);
  }

  function refreshPttLabel() {
    const btn = $("pttButton"); if (!btn) return;
    if (!state.running) {
      btn.textContent = "BẬT MICROPHONE TRƯỚC";
      btn.style.opacity = "0.5"; btn.style.background = "#111"; btn.style.color = "#a3e635";
      return;
    }
    btn.style.opacity = "1";
    if (state.pttActive) {
      btn.textContent = "🎙 ĐANG NGHE... THẢ ĐỂ GỬI";
      btn.style.background = "#a3e635"; btn.style.color = "#111";
    } else {
      btn.textContent = "GIỮ ĐỂ NÓI (phím cách)";
      btn.style.background = "#111"; btn.style.color = "#a3e635";
    }
  }

  function setPttUI() {
    refreshPttLabel();
    const orb = $("micOrb"); if (orb) orb.classList.toggle("listening", state.pttActive);
  }

  function setupPtt() {
    if (!PTT) return;
    let btn = $("pttButton");
    if (!btn) {
      btn = document.createElement("button");
      btn.id = "pttButton";
      btn.type = "button";
      Object.assign(btn.style, {
        position: "fixed", left: "50%", bottom: "calc(24px + env(safe-area-inset-bottom))", transform: "translateX(-50%)", webkitTouchCallout: "none",
        zIndex: "9999", padding: "18px 36px", fontSize: "18px", fontWeight: "700",
        borderRadius: "999px", border: "2px solid #a3e635", cursor: "pointer",
        touchAction: "none", userSelect: "none", webkitUserSelect: "none"
      });
      document.body.appendChild(btn);
    }
    btn.addEventListener("pointerdown", e => {
      e.preventDefault();
      if (btn.setPointerCapture) btn.setPointerCapture(e.pointerId);
      pttBegin();
    });
    ["pointerup", "pointercancel"].forEach(t => btn.addEventListener(t, e => { e.preventDefault(); pttEnd(); }));
    btn.addEventListener("contextmenu", e => e.preventDefault());

    window.addEventListener("keydown", e => {
      if (e.code !== "Space" || e.repeat) return;
      const tag = ((e.target && e.target.tagName) || "").toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select") return;
      e.preventDefault();
      pttBegin();
    });
    window.addEventListener("keyup", e => {
      if (e.code !== "Space") return;
      e.preventDefault();
      pttEnd();
    });
    window.addEventListener("blur", pttEnd);
    document.addEventListener("visibilitychange", () => { if (document.hidden) pttEnd(); });
    refreshPttLabel();
  }

  function rms(samples) {
    let sum = 0; for (let i = 0; i < samples.length; i++) sum += samples[i] * samples[i];
    return Math.sqrt(sum / samples.length);
  }

  function softmax(logits) {
    const max = Math.max(...logits);
    const exps = logits.map(v => Math.exp(v - max));
    const total = exps.reduce((a, b) => a + b, 0);
    return exps.map(v => v / total);
  }

  async function infer(samples) {
    if (!state.session) return null;

    if (C.inputType !== "raw_audio") {
      throw new Error("Model hiện tại chỉ hỗ trợ raw_audio input.");
    }

    const inputName = state.session.inputNames[0];
    const expectedSamples = Math.round(C.sampleRate * C.windowSeconds);

    if (samples.length !== expectedSamples) {
      throw new Error(`Waveform phải có ${expectedSamples} samples, hiện tại có ${samples.length}.`);
    }

    const tensor = new ort.Tensor("float32", samples, [1, expectedSamples]);
    const output = await state.session.run({ [inputName]: tensor });
    const out = output[state.session.outputNames[0]].data;

    if (out.length !== state.labels.length) {
      throw new Error(`Model trả về ${out.length} logits nhưng labels.json có ${state.labels.length} labels.`);
    }

    // Model xuất logits nên áp dụng Softmax.
    return softmax(Array.from(out));
  }

  // ===== Công cụ debug: tải về đúng đoạn audio đã đưa vào model =====
  function encodeWav(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    const writeStr = (o, s) => { for (let i = 0; i < s.length; i++)view.setUint8(o + i, s.charCodeAt(i)); };
    writeStr(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true);
    writeStr(8, "WAVE"); writeStr(12, "fmt "); view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true); view.setUint16(34, 16, true);
    writeStr(36, "data"); view.setUint32(40, samples.length * 2, true);
    for (let i = 0; i < samples.length; i++) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return new Blob([buffer], { type: "audio/wav" });
  }

  function downloadLastWindow() {
    if (!state.lastWindow) { setText("gameMessage", "Chưa có đoạn thu nào để tải."); return; }
    const url = URL.createObjectURL(encodeWav(state.lastWindow, C.sampleRate));
    const a = document.createElement("a");
    a.href = url;
    a.download = `model_input_${Date.now()}.wav`;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function renderProbabilities(probs) {
    const container = $("probabilityList"); if (!container) return;
    container.innerHTML = "";
    state.labels.forEach((label, i) => {
      const p = Math.max(0, Math.min(1, probs[i] || 0));
      const row = document.createElement("div"); row.className = "prob-row";
      const name = document.createElement("span"); name.textContent = label;
      const track = document.createElement("div"); const bar = document.createElement("i"); bar.style.width = (p * 100) + "%"; track.appendChild(bar);
      const value = document.createElement("b"); value.textContent = (p * 100).toFixed(1) + "%";
      row.append(name, track, value); container.appendChild(row);
    });
  }

  function updateDetection(probs) {
    const bestIndex = probs.indexOf(Math.max(...probs));
    const label = state.labels[bestIndex], confidence = probs[bestIndex] || 0;

    state.latest = { label, confidence, probs };
    const lastLabelEl = $("lastLabel");
    if (lastLabelEl) {
      if (label) {
        const food = getFoodDisplay(label);
        lastLabelEl.innerHTML = `<img src="${food.img}" alt="${food.name}" class="food-thumb"> <span>${food.name}</span>`;
      }
      else {
        lastLabelEl.textContent = "—";
      }
    }
    setText("lastConfidence", `${(confidence * 100).toFixed(1)}% confidence`);
    renderProbabilities(probs);

    if (state.game.active && state.game.order) {
      if (label === C.unknownLabel) {
        setGameFeedback("🔎 Chưa nhận ra món bạn vừa nói. Hãy thử lại nhé.");
      } else {
        handleGameDetection(label, confidence);
      }
    }
  }

  // ===== Game =====
  function chooseOrder() {
    const g = state.game;
    const outside = g.score >= 20 && Math.random() < 0.30;
    const pool = outside ? OUTSIDE_MENU : GAME_MENU;
    return pool[Math.floor(Math.random() * pool.length)];
  }
  function chooseDoubleOrder() {
    const pair = [
      { ...GAME_MENU[Math.floor(Math.random() * GAME_MENU.length)], done: false },
      { ...OUTSIDE_MENU[Math.floor(Math.random() * OUTSIDE_MENU.length)], done: false }
    ];
    return Math.random() < 0.5 ? pair : pair.reverse();
  }
  function startGame() {
    if (!state.running) { setGameFeedback("Hãy bật microphone trước khi bắt đầu."); return; }
    const g = state.game;
    cancelAnimationFrame(state.rafId);
    Object.assign(g, { active: true, score: 0, combo: 0, mistakes: 0, level: 0 });
    state.lastGameAction = 0;
    setText("score", "000"); setText("combo", "x0"); setText("mistakes", "0 / 3");
    setText("gameState", "SHIFT IN PROGRESS");
    setGameFeedback(isDoubleOrderMode
      ? "Ca làm bắt đầu! Hãy chọn món có trong thực đơn."
      : "Ca làm bắt đầu! Hãy hô đúng món khách yêu cầu.");
    $("startGame").disabled = true; $("endGame").disabled = false;
    nextOrder();
    state.rafId = requestAnimationFrame(gameTick);
  }
  function nextOrder() {
    const g = state.game; if (!g.active) return;
    g.order = isDoubleOrderMode ? chooseDoubleOrder() : chooseOrder();
    state.orderVersion++;
    state.lastGameAction = 0;
    g.patienceMax = isDoubleOrderMode
      ? Math.max(4, 5.5 - Math.floor(g.score / 50) * 0.25)
      : Math.max(2.5, 4 - Math.floor(g.score / 40) * 0.2);
    g.patience = g.patienceMax; g.lastTick = performance.now();
    setText("customerAvatar", ["🧑🏻", "👩🏻", "🧔🏻", "👩🏽"][Math.floor(Math.random() * 4)]);
    renderOrder();
    updatePatience();
    setGameFeedback(isDoubleOrderMode
      ? "Khách mới gọi 2 món. Hãy chọn món có trong thực đơn."
      : "Khách mới gọi món. Hãy nghe và trả lời.");
  }
  function renderOrder() {
    const g = state.game, orderEl = $("orderText");
    if (!g.order || !orderEl) return;
    orderEl.classList.remove("is-correct", "is-wrong");

    if (Array.isArray(g.order)) {
      orderEl.classList.add("order-list");
      orderEl.innerHTML = g.order.map(item => `
        <span class="order-choice${item.done ? " is-done is-correct" : ""}">
          <span class="order-photo">
            <img src="${item.img}" alt="" class="food-thumb">
            <span class="order-verdict" aria-hidden="true"></span>
          </span>
          <span>${item.done ? "✓ " : ""}${item.spoken}</span>
        </span>
      `).join("");
      setText("orderHint", "CHỌN MÓN CÓ TRONG THỰC ĐƠN");
      return;
    }

    orderEl.classList.remove("order-list");
    orderEl.innerHTML = `
      <span class="order-photo">
        <img src="${g.order.img}" alt="${g.order.spoken}" class="food-thumb">
        <span class="order-verdict" aria-hidden="true"></span>
      </span>
      <span>${g.order.spoken}!</span>
    `;
    setText("orderHint", g.order.inMenu ? "MÓN CÓ TRONG THỰC ĐƠN" : "MÓN NGOÀI THỰC ĐƠN · HÃY NÓI KHÔNG CÓ");
  }
  function showOrderImageResult(result) {
    const orderEl = $("orderText");
    if (!orderEl) return;
    orderEl.classList.remove("is-correct", "is-wrong");
    orderEl.classList.add(`is-${result}`);
  }
  function updatePatience() {
    const g = state.game;
    const pct = Math.max(0, g.patience / g.patienceMax * 100);
    $("gamePatience").style.width = pct + "%";
    $("gamePatience").style.background = pct < 30 ? "#ff5b4d" : "#a3e635";
    setText("patienceTime", Math.max(0, g.patience).toFixed(1) + "s");
  }
  function gameTick(now) {
    const g = state.game; if (!g.active) return;
    const dt = Math.min(.1, (now - g.lastTick) / 1000); g.lastTick = now;
    if (g.order) g.patience -= dt;
    updatePatience();
    if (g.order && g.patience <= 0) failOrder("Khách hết kiên nhẫn! Đơn bị bỏ lỡ.");
    if (g.active) state.rafId = requestAnimationFrame(gameTick);
  }
  function failOrder(message) {
    const g = state.game;
    if (g.order) showOrderImageResult("wrong");
    g.order = null; g.combo = 0; g.mistakes++;
    state.orderVersion++;
    state.lastGameAction = performance.now();
    setText("combo", "x0"); setText("mistakes", `${g.mistakes} / 3`); setGameFeedback(message, "wrong");
    if (g.mistakes >= 3) { endGame(true); return; }
    setTimeout(() => { if (g.active) nextOrder(); }, 650);
  }
  function handleGameDetection(label, confidence) {
    const g = state.game; if (!g.active || !g.order) return;

    // Tránh đếm một lần nói nhiều lần.
    if (performance.now() - state.lastGameAction < 900) return;

    if (Array.isArray(g.order)) {
      const menuItem = g.order.find(item => item.inMenu);
      if (!menuItem) return;

      if (label === menuItem.label) {
        state.lastGameAction = performance.now();
        menuItem.done = true;
        renderOrder();
        g.combo++; g.score += 12 + g.combo * 2;
        setText("score", String(g.score).padStart(3, "0")); setText("combo", "x" + g.combo);
        setGameFeedback(`✅ Chính xác! Đã chọn "${menuItem.spoken}" · ${(confidence * 100).toFixed(1)}%`, "correct");
        g.order = null; setTimeout(() => { if (g.active) nextOrder(); }, 500);
      } else if (label === C.rejectLabel || GAME_MENU.some(item => item.label === label)) {
        failOrder(`❌ Sai rồi! Hãy chọn đúng món có trong thực đơn. Mất combo!`);
      }
      return;
    }

    if (label === g.order.label || (!g.order.inMenu && label === C.rejectLabel)) {
      state.lastGameAction = performance.now();
      showOrderImageResult("correct");
      g.combo++; g.score += 10 + g.combo * 2;
      setText("score", String(g.score).padStart(3, "0")); setText("combo", "x" + g.combo);
      setGameFeedback(
        `✅ Chính xác! ${g.order.inMenu ? `Đã nhận món "${g.order.spoken}"` : "Đã từ chối món ngoài thực đơn"} · ${(confidence * 100).toFixed(1)}%`,
        "correct"
      );
      g.order = null; setTimeout(() => { if (g.active) nextOrder(); }, 500);
    } else if (label === C.rejectLabel || GAME_MENU.some(x => x.label === label)) {
      const heard = getFoodDisplay(label).name;
      failOrder(`❌ Sai rồi! Khách gọi "${g.order.spoken}", nhưng bạn nói "${heard}". Mất combo!`);
    }
  }
  function endGame(gameOver = false) {
    const g = state.game; g.active = false;
    cancelAnimationFrame(state.rafId);
    state.orderVersion++;
    setText("gameState", gameOver ? "GAME OVER" : "SHIFT FINISHED");
    setGameFeedback(
      `${gameOver ? "❌ Hết 3 lượt vi phạm" : "Ca làm đã kết thúc"} · Tổng điểm: ${g.score}`,
      gameOver ? "wrong" : "info"
    );
    $("startGame").disabled = false; $("endGame").disabled = true;
  }

  // ===== Microphone =====
  function releaseAudio() {
    if (state.processor) { state.processor.disconnect(); state.processor.onaudioprocess = null; state.processor = null; }
    if (state.filter) { state.filter.disconnect(); state.filter = null; }
    if (state.source) { state.source.disconnect(); state.source = null; }
    if (state.stream) { state.stream.getTracks().forEach(t => t.stop()); state.stream = null; }
    if (state.audioContext) { state.audioContext.close(); state.audioContext = null; }
  }

  // Mặc định: AudioContext 16 kHz (trình duyệt tự resample, acc cao nhất khi thử).
  // Nếu không tạo được, hoặc mở trang với ?ctx=default, dùng context của thiết bị
  // rồi resample có lọc về 16 kHz.
  function createAudioGraph(stream) {
    const AC = window.AudioContext || window.webkitAudioContext;
    const forceDefault = new URLSearchParams(location.search).get("ctx") === "default";
    let ctx = null;
    try {
      if (forceDefault) throw new Error("ctx=default");
      ctx = new AC({ sampleRate: C.sampleRate });
      state.source = ctx.createMediaStreamSource(stream);
    } catch (err) {
      if (ctx) ctx.close();
      ctx = new AC();
      state.source = ctx.createMediaStreamSource(stream);
    }
    state.audioContext = ctx;
    return ctx;
  }

  async function startMicrophone() {
    if (state.running || state.starting) return;
    state.starting = true;
    const microphoneVersion = ++state.microphoneVersion;
    const cancelled = () => microphoneVersion !== state.microphoneVersion;

    if (!navigator.mediaDevices?.getUserMedia) {
      state.starting = false;
      setGameFeedback("Trình duyệt không hỗ trợ microphone hoặc trang chưa chạy HTTPS.", "wrong");
      return;
    }
    try {
      if (!state.session) await loadModel();
      if (cancelled()) return;

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: { ideal: 1 },
          sampleRate: { ideal: 48000 },
          echoCancellation: { ideal: MIC_FX.echoCancellation },
          noiseSuppression: { ideal: MIC_FX.noiseSuppression },
          autoGainControl: { ideal: MIC_FX.autoGainControl }
        },
        video: false
      });
      if (cancelled()) { stream.getTracks().forEach(t => t.stop()); return; }
      state.stream = stream;
      console.log("Microphone settings:", stream.getAudioTracks()[0].getSettings());

      const ctx = createAudioGraph(stream);
      await ctx.resume();
      if (cancelled()) { releaseAudio(); return; }
      console.log("AudioContext sample rate:", ctx.sampleRate);

      const resample = createResampler(ctx.sampleRate, C.sampleRate);
      state.processor = ctx.createScriptProcessor(2048, 1, 1);

      clearPreRoll();
      resetUtterance();
      state.pendingUtterances = [];
      state.inferenceBusy = false;
      state.running = true;

      state.processor.onaudioprocess = event => {
        if (!state.running) return;

        const input = event.inputBuffer.getChannelData(0);
        const resampled = resample(input);
        if (resampled.length === 0) return;

        // Khuếch đại số để VAD nhạy hơn. Model có InstanceNorm nên không bị ảnh hưởng.
        const gain = C.micGain || 1;
        const samples = new Float32Array(resampled.length);
        for (let i = 0; i < resampled.length; i++)samples[i] = resampled[i] * gain;
        const level = rms(samples);

        setText("rmsValue", level.toFixed(3));
        const bar = $("rmsBar"); if (bar) bar.style.width = Math.min(100, level * 2500) + "%";
        const orb = $("micOrb"); if (orb && !PTT) orb.classList.toggle("listening", level > C.rmsThreshold);

        processAudioBlock(samples, level);
      };

      const highpass = ctx.createBiquadFilter();
      highpass.type = "highpass";
      highpass.frequency.value = 120;
      highpass.Q.value = 0.707;
      state.filter = highpass;

      state.source.connect(highpass);
      highpass.connect(state.processor);
      state.processor.connect(ctx.destination);

      updateMicUI(true);
      setGameFeedback(PTT ? "Microphone đã bật. Giữ nút (hoặc phím cách) để nói, thả ra để gửi." : "Microphone đã bật. Hãy nói sau khi khách gọi món.");
      setModelMessage("Model đang chạy trên thiết bị bằng ONNX Runtime Web / WASM.");
    } catch (err) {
      state.running = false;
      releaseAudio();
      const msg = err.name === "NotAllowedError" ? "Bạn chưa cấp quyền microphone. Hãy cho phép trong trình duyệt." : err.message;
      setGameFeedback("Không thể bật microphone: " + msg, "wrong");
      setModelMessage(msg);
    } finally {
      state.starting = false;
    }
  }
  function stopMicrophone() {
    state.running = false;
    state.microphoneVersion++;
    state.inferenceBusy = false;
    state.pendingUtterances = [];
    state.pttActive = false;
    state.pttTail = 0;
    resetUtterance();
    releaseAudio();
    updateMicUI(false);
    if (state.game.active) endGame(false);
  }

  function setupTabs() {
    document.querySelectorAll(".mode-tab").forEach(tab => tab.addEventListener("click", () => {
      const mode = tab.dataset.mode; state.mode = mode;
      document.querySelectorAll(".mode-tab").forEach(t => { const active = t === tab; t.classList.toggle("active", active); t.setAttribute("aria-selected", String(active)); });
      $("gameMode").hidden = mode !== "game"; $("gameMode").classList.toggle("active", mode === "game");
      $("testMode").hidden = mode !== "test"; $("testMode").classList.toggle("active", mode === "test");
    }));
  }
  function setupOrderModeToggle() {
    const button = $("toggleOrderMode");
    button.addEventListener("click", () => {
      isDoubleOrderMode = !isDoubleOrderMode;
      button.textContent = isDoubleOrderMode ? "🍽️ CHẾ ĐỘ 2 MÓN: BẬT" : "🍽️ CHẾ ĐỘ 1 MÓN: BẬT";
      button.setAttribute("aria-pressed", String(isDoubleOrderMode));
      setText("orderModeHint", isDoubleOrderMode
        ? "Trong 2 món, hãy nói món có trong thực đơn."
        : "Nói đúng món khách yêu cầu; với món ngoài thực đơn, nói “Không có”.");
      if (state.game.active) {
        nextOrder();
        setGameFeedback(isDoubleOrderMode
          ? "Đã chuyển sang chế độ 2 món."
          : "Đã chuyển sang chế độ 1 món.");
      }
    });
  }
  function setupNav() {
    const toggle = $("menuToggle"), nav = $("nav");
    toggle.addEventListener("click", () => nav.classList.toggle("open"));
    nav.querySelectorAll("a").forEach(a => a.addEventListener("click", () => nav.classList.remove("open")));
  }

  $("enableMic").addEventListener("click", startMicrophone);
  $("testMic").addEventListener("click", startMicrophone);
  $("startGame").addEventListener("click", startGame);
  $("endGame").addEventListener("click", () => endGame(false));
  // Tùy chọn: thêm <button id="saveClip"> vào HTML để tải đoạn audio đã đưa vào model.
  const saveClip = $("saveClip"); if (saveClip) saveClip.addEventListener("click", downloadLastWindow);
  setupTabs(); setupNav(); setupPtt(); setupOrderModeToggle();
  window.addEventListener("beforeunload", stopMicrophone);
  // Tải model sớm để panel test hiện trạng thái sẵn sàng.
  loadModel().catch(err => console.warn("Model not ready yet:", err.message));
})();
