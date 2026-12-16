const messagesElement = document.getElementById("messages");
const welcomeElement = document.getElementById("welcome");
const formElement = document.getElementById("chat-form");
const questionElement = document.getElementById("question");
const sendButton = document.getElementById("send-button");
const voiceButton = document.getElementById("voice-button");
const modeDescription = document.getElementById("mode-description");
const composerHint = document.getElementById("composer-hint");
const sourceDrawer = document.getElementById("source-drawer");
const sourceBackdrop = document.getElementById("source-backdrop");
const appElement = document.querySelector(".app");
const sourceReference = document.getElementById("source-reference");
const sourceTitle = document.getElementById("source-title");
const sourceMeta = document.getElementById("source-meta");
const sourceExcerpt = document.getElementById("source-excerpt");
const sourceYoutube = document.getElementById("source-youtube");
const noSourceLink = document.getElementById("no-source-link");
let sourceTrigger = null;
const conversation = [];
let currentMode = "basic";
let busy = false;
let liveActive = false;
let liveStarting = false;
let liveSocket = null;
let liveInputContext = null;
let liveOutputContext = null;
let liveStream = null;
let liveProcessor = null;
let liveInputSource = null;
let liveMuteGain = null;
let livePlaybackTime = 0;
const livePlaybackSources = new Set();
let liveOutputText = "";
let liveSources = [];
let liveResponseElement = null;
let liveResearchElement = null;
let liveInputElement = null;
let liveInputText = "";
let liveInputInterimText = "";

const modeCopy = {
  basic: {
    description: "Search video titles, descriptions, tags, and channel metadata.",
    hint: "Basic searches metadata only",
  },
  advanced: {
    description: "Search transcripts as well as video metadata, with timestamped sources.",
    hint: "Advanced searches transcripts + metadata",
  },
};

function setMode(mode) {
  currentMode = mode;
  document.querySelectorAll(".mode-button").forEach((button) => {
    const active = button.dataset.mode === mode;
    button.classList.toggle("is-active", active);
    button.setAttribute("aria-pressed", String(active));
  });
  modeDescription.textContent = modeCopy[mode].description;
  if (!liveActive && !liveStarting) {
    composerHint.textContent = modeCopy[mode].hint;
  }
  questionElement.placeholder = mode === "basic"
    ? "Ask about video titles, descriptions, tags, or channels..."
    : "Ask about a video topic or something said in the transcripts...";
}

function scrollToBottom() {
  messagesElement.scrollTop = messagesElement.scrollHeight;
  window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });
}

function addMessage(role, text, sources = [], answerHtml = "", responseTimeMs = null) {
  welcomeElement.hidden = true;
  const row = document.createElement("article");
  row.className = `chat-message ${role}`;

  if (role !== "user") {
    const avatar = document.createElement("div");
    avatar.className = "message-avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = "Y";
    row.append(avatar);
  }

  const content = document.createElement("div");
  content.className = "message-content";
  const label = document.createElement("div");
  label.className = "message-label";
  label.textContent = role === "user" ? "You" : role === "error" ? "Couldn’t answer" : "YT Assistant";
  content.append(label);

  if (role === "user") {
    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    bubble.textContent = text;
    content.append(bubble);
    const avatar = document.createElement("div");
    avatar.className = "message-avatar user-avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = "Y";
    row.append(content, avatar);
  } else {
    const copy = document.createElement("div");
    copy.className = "message-copy";
    if (role === "error") copy.classList.add("error-message");
    if (role === "assistant" && answerHtml) {
      // The server sanitizes this Markdown HTML with Bleach before returning it.
      copy.innerHTML = answerHtml;
    } else {
      copy.textContent = text;
    }
    content.append(copy);
    copy.querySelectorAll('a[href^="#source-"]').forEach((citation) => {
      citation.classList.add("citation-link");
      citation.addEventListener("click", (event) => {
        event.preventDefault();
        const ref = citation.getAttribute("href").slice("#source-".length);
        const source = sources.find((item) => item.ref === ref);
        if (source) openSource(source);
      });
    });
    if (role === "assistant" && Number.isFinite(responseTimeMs)) {
      const responseTime = document.createElement("div");
      responseTime.className = "response-time";
      responseTime.textContent = `Response time · ${(responseTimeMs / 1000).toFixed(2)} s`;
      content.append(responseTime);
    }
    if (sources.length) content.append(renderSources(sources));
    row.append(content);
  }

  messagesElement.append(row);
  scrollToBottom();
}

function startLiveResponse() {
  if (liveResponseElement) return liveResponseElement;

  welcomeElement.hidden = true;
  const row = document.createElement("article");
  row.className = "chat-message assistant live-response";
  const avatar = document.createElement("div");
  avatar.className = "message-avatar";
  avatar.setAttribute("aria-hidden", "true");
  avatar.textContent = "Y";

  const content = document.createElement("div");
  content.className = "message-content";
  const label = document.createElement("div");
  label.className = "message-label";
  label.textContent = "YT Assistant";
  const copy = document.createElement("div");
  copy.className = "message-copy live-response-copy";
  copy.setAttribute("aria-live", "polite");
  content.append(label, copy);
  row.append(avatar, content);
  messagesElement.append(row);
  liveResponseElement = copy;
  scrollToBottom();
  return copy;
}

function startLiveUserTranscript() {
  if (liveInputElement) return liveInputElement;

  welcomeElement.hidden = true;
  const row = document.createElement("article");
  row.className = "chat-message user live-user-transcript";
  const content = document.createElement("div");
  content.className = "message-content";
  const label = document.createElement("div");
  label.className = "message-label";
  label.textContent = "You";
  const bubble = document.createElement("div");
  bubble.className = "message-bubble live-user-copy";
  bubble.setAttribute("aria-live", "polite");
  content.append(label, bubble);
  const avatar = document.createElement("div");
  avatar.className = "message-avatar user-avatar";
  avatar.setAttribute("aria-hidden", "true");
  avatar.textContent = "Y";
  row.append(content, avatar);
  messagesElement.append(row);
  liveInputElement = bubble;
  scrollToBottom();
  return bubble;
}

function updateLiveUserTranscript(text, interim = false) {
  if (!text) return;
  const bubble = startLiveUserTranscript();
  if (interim) {
    liveInputInterimText = text;
  } else {
    liveInputText += text;
    liveInputInterimText = "";
  }
  bubble.textContent = liveInputText + liveInputInterimText;
  scrollToBottom();
}

function finalizeLiveUserTranscript() {
  if (!liveInputElement) return;
  const text = (liveInputText + liveInputInterimText).trim();
  if (text) conversation.push({ role: "user", content: text });
  liveInputElement = null;
  liveInputText = "";
  liveInputInterimText = "";
}

function sendLiveConversationHistory() {
  const history = conversation.slice(-8);
  if (!history.length) return;
  sendLiveMessage({
    clientContent: {
      turns: history.map((message) => ({
        role: message.role === "assistant" ? "model" : "user",
        parts: [{ text: message.content }],
      })),
      turnComplete: false,
    },
  });
}

function appendLiveText(text) {
  if (!text) return;
  const copy = startLiveResponse();
  copy.textContent += text;
  scrollToBottom();
}

function finalizeLiveResponse() {
  if (!liveResponseElement) return;
  const answer = liveResponseElement.textContent.trim();
  const responseElement = liveResponseElement;
  const sources = [...liveSources];
  if (answer) {
    conversation.push({ role: "assistant", content: answer });
    if (sources.length) {
      const sourcesElement = renderSources(sources);
      responseElement.parentElement.append(sourcesElement);
    }
  }
  liveResponseElement = null;
  liveOutputText = "";
  liveSources = [];
}

function showLiveResearchStatus() {
  if (liveResearchElement) return;
  welcomeElement.hidden = true;
  const row = document.createElement("article");
  row.className = "chat-message assistant live-research";
  const avatar = document.createElement("div");
  avatar.className = "message-avatar";
  avatar.setAttribute("aria-hidden", "true");
  avatar.textContent = "Y";
  const content = document.createElement("div");
  content.className = "message-content";
  const label = document.createElement("div");
  label.className = "message-label";
  label.textContent = "YT Assistant";
  const status = document.createElement("div");
  status.className = "message-bubble live-research-status";
  status.textContent = "Working on the research part...";
  status.setAttribute("role", "status");
  status.setAttribute("aria-live", "polite");
  content.append(label, status);
  row.append(avatar, content);
  messagesElement.append(row);
  liveResearchElement = row;
  scrollToBottom();
}

function hideLiveResearchStatus() {
  liveResearchElement?.remove();
  liveResearchElement = null;
}

function renderSources(sources) {
  const list = document.createElement("div");
  list.className = "sources";
  const heading = document.createElement("div");
  heading.className = "sources-heading";
  heading.textContent = "CITATIONS";
  list.append(heading);

  sources.forEach((source) => {
    const item = document.createElement("button");
    item.className = "source-item";
    item.type = "button";
    item.setAttribute("aria-label", `Open source ${source.ref}: ${source.title}`);
    const ref = document.createElement("span");
    ref.className = "source-ref";
    ref.textContent = `[${source.ref}]`;
    const title = document.createElement("span");
    title.className = "source-item-title";
    title.textContent = source.title || "Video source";
    const arrow = document.createElement("span");
    arrow.setAttribute("aria-hidden", "true");
    arrow.textContent = "↗";
    item.append(ref, title, arrow);
    item.addEventListener("click", () => openSource(source));
    list.append(item);
  });
  return list;
}

function openSource(source) {
  sourceTrigger = document.activeElement;
  sourceReference.textContent = `[${source.ref}]`;
  sourceTitle.textContent = source.title || "Video source";
  const details = [source.kind, source.language, source.timestamp].filter(Boolean);
  sourceMeta.textContent = details.join(" · ");
  sourceExcerpt.textContent = source.excerpt || "No excerpt is available.";
  sourceYoutube.hidden = !source.url;
  noSourceLink.hidden = Boolean(source.url);
  if (source.url) sourceYoutube.href = source.url;

  sourceDrawer.inert = false;
  sourceDrawer.setAttribute("aria-hidden", "false");
  sourceDrawer.classList.add("is-open");
  sourceBackdrop.classList.add("is-open");
  appElement.inert = true;
  document.body.classList.add("drawer-open");
  document.getElementById("close-source").focus();
}

function closeSource() {
  sourceDrawer.inert = true;
  sourceDrawer.setAttribute("aria-hidden", "true");
  sourceDrawer.classList.remove("is-open");
  sourceBackdrop.classList.remove("is-open");
  appElement.inert = false;
  document.body.classList.remove("drawer-open");
  if (sourceTrigger instanceof HTMLElement) sourceTrigger.focus();
  sourceTrigger = null;
}

function showTyping() {
  const row = document.createElement("article");
  row.className = "chat-message assistant";
  row.id = "typing-indicator";
  const avatar = document.createElement("div");
  avatar.className = "message-avatar";
  avatar.textContent = "Y";
  avatar.setAttribute("aria-hidden", "true");
  const content = document.createElement("div");
  content.className = "message-content";
  const label = document.createElement("div");
  label.className = "message-label";
  label.textContent = "Searching the knowledge base";
  const indicator = document.createElement("div");
  indicator.className = "message-bubble typing";
  indicator.setAttribute("aria-label", "Assistant is thinking");
  for (let i = 0; i < 3; i += 1) indicator.append(document.createElement("span"));
  content.append(label, indicator);
  row.append(avatar, content);
  messagesElement.append(row);
  scrollToBottom();
}

function removeTyping() {
  document.getElementById("typing-indicator")?.remove();
}

async function sendMessage(text) {
  const message = text.trim();
  if (!message || busy) return;

  const history = conversation.slice(-8);
  const requestStartedAt = performance.now();
  conversation.push({ role: "user", content: message });
  addMessage("user", message);
  questionElement.value = "";
  questionElement.style.height = "auto";
  setBusy(true);
  showTyping();

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, mode: currentMode, history }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "The request failed.");
    removeTyping();
    const responseTimeMs = performance.now() - requestStartedAt;
    addMessage(
      "assistant",
      payload.answer,
      payload.sources || [],
      payload.answer_html || "",
      responseTimeMs,
    );
    conversation.push({ role: "assistant", content: payload.answer });
  } catch (error) {
    removeTyping();
    addMessage("error", error instanceof Error ? error.message : "Something went wrong.");
    conversation.pop();
  } finally {
    setBusy(false);
    questionElement.focus();
  }
}

function setBusy(value) {
  busy = value;
  sendButton.disabled = value || liveActive || liveStarting;
  questionElement.disabled = value || liveActive || liveStarting;
  document.querySelectorAll(".mode-button").forEach((button) => {
    button.disabled = value || liveActive || liveStarting;
  });
  document.getElementById("clear-chat").disabled = value || liveActive || liveStarting;
  voiceButton.disabled = value || liveStarting;
  sendButton.querySelector("span").textContent = value ? "Searching" : "Send";
}

function setVoiceStatus(text) {
  composerHint.textContent = text;
}

function setVoiceActive(active) {
  liveActive = active;
  voiceButton.classList.toggle("is-active", active);
  voiceButton.setAttribute("aria-pressed", String(active));
  voiceButton.setAttribute(
    "aria-label",
    active ? "Stop voice conversation" : "Start voice conversation",
  );
  voiceButton.querySelector("span").textContent = active ? "Stop" : "Voice";
  if (active) setVoiceStatus("Listening...");
  setBusy(busy);
}

function bytesToBase64(bytes) {
  let binary = "";
  const chunkSize = 0x8000;
  for (let index = 0; index < bytes.length; index += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(index, index + chunkSize));
  }
  return btoa(binary);
}

function base64ToBytes(base64) {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return bytes;
}

function resampleTo16k(samples, inputRate) {
  if (inputRate === 16000) return samples;
  const outputLength = Math.round(samples.length * 16000 / inputRate);
  const output = new Float32Array(outputLength);
  for (let index = 0; index < outputLength; index += 1) {
    const sourcePosition = index * inputRate / 16000;
    const left = Math.floor(sourcePosition);
    const right = Math.min(left + 1, samples.length - 1);
    const fraction = sourcePosition - left;
    output[index] = samples[left] * (1 - fraction) + samples[right] * fraction;
  }
  return output;
}

function pcm16FromFloat(samples) {
  const bytes = new ArrayBuffer(samples.length * 2);
  const view = new DataView(bytes);
  for (let index = 0; index < samples.length; index += 1) {
    const value = Math.max(-1, Math.min(1, samples[index]));
    view.setInt16(index * 2, value < 0 ? value * 0x8000 : value * 0x7fff, true);
  }
  return new Uint8Array(bytes);
}

function sendLiveMessage(message) {
  if (liveSocket?.readyState === WebSocket.OPEN) {
    liveSocket.send(JSON.stringify(message));
  }
}

function playLiveAudio(base64Audio) {
  if (!liveOutputContext) return;
  const bytes = base64ToBytes(base64Audio);
  if (bytes.length < 2) return;
  const samples = new Int16Array(bytes.buffer, bytes.byteOffset, bytes.length / 2);
  const floatSamples = new Float32Array(samples.length);
  for (let index = 0; index < samples.length; index += 1) {
    floatSamples[index] = samples[index] / 32768;
  }

  const buffer = liveOutputContext.createBuffer(1, floatSamples.length, 24000);
  buffer.copyToChannel(floatSamples, 0);
  const source = liveOutputContext.createBufferSource();
  source.buffer = buffer;
  source.connect(liveOutputContext.destination);
  livePlaybackTime = Math.max(liveOutputContext.currentTime + 0.02, livePlaybackTime);
  source.start(livePlaybackTime);
  livePlaybackTime += buffer.duration;
  livePlaybackSources.add(source);
  source.onended = () => livePlaybackSources.delete(source);
}

function stopLivePlayback() {
  livePlaybackSources.forEach((source) => {
    try {
      source.stop();
    } catch {
      // The source may already have finished.
    }
  });
  livePlaybackSources.clear();
  livePlaybackTime = 0;
}

async function runLiveToolCall(functionCall) {
  const response = await fetch("/api/live/tool", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name: functionCall.name,
      arguments: functionCall.args || {},
    }),
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "The knowledge search failed.");
  return payload;
}

async function handleLiveToolCalls(functionCalls) {
  finalizeLiveUserTranscript();
  setVoiceStatus("Working on the research part...");
  showLiveResearchStatus();
  try {
    const results = await Promise.all(functionCalls.map(runLiveToolCall));
    results.forEach((payload) => {
      payload.sources?.forEach((source) => {
        if (!liveSources.some((item) => item.ref === source.ref)) {
          liveSources.push(source);
        }
      });
    });
    sendLiveMessage({
      toolResponse: {
        functionResponses: functionCalls.map((functionCall, index) => ({
          id: functionCall.id,
          name: functionCall.name,
          response: {
            ...results[index].result,
            scheduling: "INTERRUPT",
          },
        })),
      },
    });
    setVoiceStatus("Research complete — speaking...");
    hideLiveResearchStatus();
  } catch (error) {
    sendLiveMessage({
      toolResponse: {
        functionResponses: functionCalls.map((functionCall) => ({
          id: functionCall.id,
          name: functionCall.name,
          response: {
            found: false,
            error: error instanceof Error ? error.message : "The knowledge search failed.",
            scheduling: "INTERRUPT",
          },
        })),
      },
    });
    setVoiceStatus("The research could not be completed.");
    hideLiveResearchStatus();
    addMessage("error", error instanceof Error ? error.message : "The knowledge search failed.");
  }
}

function handleLiveMessage(message) {
  if (message.error) {
    throw new Error(message.error.message || "Gemini Live failed.");
  }

  if (Object.prototype.hasOwnProperty.call(message, "setupComplete")) {
    liveStarting = false;
    sendLiveConversationHistory();
    setVoiceActive(true);
    return;
  }

  if (message.serverContent) {
    const content = message.serverContent;
    const parts = content.modelTurn?.parts || [];
    parts.forEach((part) => {
      if (part.inlineData?.data) playLiveAudio(part.inlineData.data);
    });

    if (content.interimInputTranscription?.text) {
      updateLiveUserTranscript(content.interimInputTranscription.text, true);
    }
    if (content.inputTranscription?.text) {
      updateLiveUserTranscript(content.inputTranscription.text);
    }
    if (content.outputTranscription?.text) {
      finalizeLiveUserTranscript();
      liveOutputText += content.outputTranscription.text;
      appendLiveText(content.outputTranscription.text);
    }
    if (content.interrupted) {
      stopLivePlayback();
      liveOutputText = "";
      finalizeLiveUserTranscript();
      finalizeLiveResponse();
      setVoiceStatus("Listening...");
    }
    if (content.turnComplete) {
      finalizeLiveUserTranscript();
      finalizeLiveResponse();
      setVoiceStatus("Listening...");
    }
  }

  if (message.toolCall?.functionCalls?.length) {
    handleLiveToolCalls(message.toolCall.functionCalls);
  }
}

async function startMicrophone() {
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass) throw new Error("This browser does not support voice audio.");

  liveInputContext = new AudioContextClass({ sampleRate: 16000 });
  if (!liveInputContext) throw new Error("Could not start the microphone.");
  await liveInputContext.resume();
  liveStream = await navigator.mediaDevices.getUserMedia({
    audio: {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    },
  });
  liveInputSource = liveInputContext.createMediaStreamSource(liveStream);
  liveProcessor = liveInputContext.createScriptProcessor(4096, 1, 1);
  liveMuteGain = liveInputContext.createGain();
  liveMuteGain.gain.value = 0;
  liveProcessor.onaudioprocess = (event) => {
    const samples = resampleTo16k(
      event.inputBuffer.getChannelData(0),
      liveInputContext.sampleRate,
    );
    sendLiveMessage({
      realtimeInput: {
        audio: {
          data: bytesToBase64(pcm16FromFloat(samples)),
          mimeType: "audio/pcm;rate=16000",
        },
      },
    });
  };
  liveInputSource.connect(liveProcessor);
  liveProcessor.connect(liveMuteGain);
  liveMuteGain.connect(liveInputContext.destination);
}

function cleanupLiveSession() {
  if (liveProcessor) {
    liveProcessor.disconnect();
    liveProcessor.onaudioprocess = null;
  }
  if (liveInputSource) liveInputSource.disconnect();
  if (liveMuteGain) liveMuteGain.disconnect();
  liveStream?.getTracks().forEach((track) => track.stop());
  liveInputContext?.close().catch(() => {});
  liveOutputContext?.close().catch(() => {});
  stopLivePlayback();
  liveProcessor = null;
  liveInputSource = null;
  liveMuteGain = null;
  liveStream = null;
  liveInputContext = null;
  liveOutputContext = null;
  liveOutputText = "";
  liveSources = [];
  liveResponseElement = null;
  liveInputElement = null;
  liveInputText = "";
  liveInputInterimText = "";
  hideLiveResearchStatus();
}

function stopLiveVoice(closeSocket = true) {
  if (closeSocket && liveSocket?.readyState === WebSocket.OPEN) {
    sendLiveMessage({ realtimeInput: { audioStreamEnd: true } });
    liveSocket.close(1000, "Voice conversation stopped");
  }
  liveSocket = null;
  liveStarting = false;
  cleanupLiveSession();
  setVoiceActive(false);
  setVoiceStatus(modeCopy[currentMode].hint);
}

async function startLiveVoice() {
  if (liveActive || liveStarting) {
    stopLiveVoice();
    return;
  }

  liveStarting = true;
  setVoiceActive(false);
  setVoiceStatus("Starting voice...");
  try {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) throw new Error("This browser does not support voice audio.");
    liveOutputContext = new AudioContextClass({ sampleRate: 24000 });
    await liveOutputContext.resume();

    const socketProtocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const socketUrl = `${socketProtocol}//${window.location.host}/ws/live`;
    liveSocket = new WebSocket(socketUrl);
    await new Promise((resolve, reject) => {
      liveSocket.addEventListener("open", resolve, { once: true });
      liveSocket.addEventListener(
        "error",
        () => reject(new Error("Could not connect to Gemini Live.")),
        { once: true },
      );
    });
    await startMicrophone();
    liveSocket.addEventListener("message", async (event) => {
      try {
        const messageText = event.data instanceof Blob
          ? await event.data.text()
          : event.data;
        handleLiveMessage(JSON.parse(messageText));
      } catch (error) {
        addMessage("error", error instanceof Error ? error.message : "Voice response failed.");
      }
    });
    liveSocket.addEventListener("close", () => {
      if (liveActive || liveStarting) stopLiveVoice(false);
    });

    sendLiveMessage({
      setup: {
        model: "models/gemini-4-live",
        generationConfig: {
          responseModalities: ["AUDIO"],
          speechConfig: {
            voiceConfig: {
              prebuiltVoiceConfig: {
                voiceName: "Kore",
              },
            },
          },
        },
        systemInstruction: {
          parts: [{
            text: "You are YT Assistant, a friendly voice helper for a YouTube video library. "
              + "Use the search_knowledge_base tool for questions about the videos or their topics. "
              + "Use only the returned evidence and do not make up facts. Explain unfamiliar terms "
              + "in simple, everyday English. Keep spoken answers medium length, usually 4-7 short "
              + "sentences. Mention source labels such as [S1] when you use evidence.",
          }],
        },
        tools: [{
          functionDeclarations: [{
            name: "search_knowledge_base",
            description: "Search the application's YouTube video metadata and transcripts.",
            parameters: {
              type: "object",
              properties: {
                query: {
                  type: "string",
                  description: "A focused search phrase based on the user's question.",
                },
                mode: {
                  type: "string",
                  enum: ["basic", "advanced"],
                  description: "Use basic for metadata or advanced for transcript details.",
                },
                language: {
                  type: "string",
                  description: "Optional transcript language, such as en or hi.",
                },
              },
              required: ["query", "mode"],
            },
            behavior: "NON_BLOCKING",
          }],
        }],
        inputAudioTranscription: {},
        outputAudioTranscription: {},
      },
    });
  } catch (error) {
    stopLiveVoice(false);
    addMessage("error", error instanceof Error ? error.message : "Voice conversation failed.");
  }
}

formElement.addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage(questionElement.value);
});

questionElement.addEventListener("input", () => {
  questionElement.style.height = "auto";
  questionElement.style.height = `${Math.min(questionElement.scrollHeight, 150)}px`;
});

questionElement.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    formElement.requestSubmit();
  }
});

document.querySelectorAll(".mode-button").forEach((button) => {
  button.addEventListener("click", () => setMode(button.dataset.mode));
});

document.querySelectorAll(".suggestion").forEach((button) => {
  button.addEventListener("click", () => sendMessage(button.dataset.prompt));
});

voiceButton.addEventListener("click", startLiveVoice);

document.getElementById("clear-chat").addEventListener("click", () => {
  conversation.length = 0;
  messagesElement.replaceChildren(welcomeElement);
  welcomeElement.hidden = false;
  questionElement.focus();
});

document.getElementById("close-source").addEventListener("click", closeSource);
sourceBackdrop.addEventListener("click", closeSource);
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && sourceDrawer.classList.contains("is-open")) {
    closeSource();
  }
});

setMode(currentMode);
