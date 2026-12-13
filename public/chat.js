const messagesElement = document.getElementById("messages");
const welcomeElement = document.getElementById("welcome");
const formElement = document.getElementById("chat-form");
const questionElement = document.getElementById("question");
const sendButton = document.getElementById("send-button");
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
  composerHint.textContent = modeCopy[mode].hint;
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
    avatar.textContent = "R";
    row.append(avatar);
  }

  const content = document.createElement("div");
  content.className = "message-content";
  const label = document.createElement("div");
  label.className = "message-label";
  label.textContent = role === "user" ? "You" : role === "error" ? "Couldn’t answer" : "RDO Assistant";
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
  avatar.textContent = "R";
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
  sendButton.disabled = value;
  questionElement.disabled = value;
  document.querySelectorAll(".mode-button").forEach((button) => {
    button.disabled = value;
  });
  document.getElementById("clear-chat").disabled = value;
  sendButton.querySelector("span").textContent = value ? "Searching" : "Send";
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
