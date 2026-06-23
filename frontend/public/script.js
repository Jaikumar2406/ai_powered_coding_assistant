const API_BASE = "http://localhost:8000";

const form = document.getElementById("inputForm");
const textInput = document.getElementById("textInput");
const sendBtn = document.getElementById("sendBtn");
const chatBox = document.getElementById("chatBox");
const statusBar = document.getElementById("statusBar");
const sessionInput = document.getElementById("sessionInput");

let activeAudio = null;
let screenStream = null;
let captureInterval = null;

document.getElementById("screenBtn").addEventListener("click", toggleScreenShare);

async function toggleScreenShare() {
  const btn = document.getElementById("screenBtn");
  const indicator = document.getElementById("screenIndicator");
  if (screenStream) {
    stopCapture();
    screenStream.getTracks().forEach(t => t.stop());
    screenStream = null;
    btn.textContent = "Share Screen";
    btn.classList.remove("active");
    indicator.textContent = "";
    indicator.classList.remove("active");
  } else {
    try {
      screenStream = await navigator.mediaDevices.getDisplayMedia({ video: true });
      btn.textContent = "Stop Sharing";
      btn.classList.add("active");
      indicator.textContent = "\u25cf Starting...";
      indicator.classList.add("active");
      screenStream.getVideoTracks()[0].onended = () => {
        stopCapture();
        screenStream = null;
        btn.textContent = "Share Screen";
        btn.classList.remove("active");
        indicator.textContent = "";
        indicator.classList.remove("active");
      };
      startCapture();
    } catch {
      screenStream = null;
    }
  }
}

function startCapture() {
  const video = document.createElement("video");
  video.srcObject = screenStream;
  video.play();

  const canvas = document.getElementById("screenCanvas");
  const ctx = canvas.getContext("2d");
  const indicator = document.getElementById("screenIndicator");

  let frameCount = 0;

  captureInterval = setInterval(() => {
    if (!screenStream) return;

    if (video.videoWidth === 0 || video.videoHeight === 0) {
      return; // video not ready yet
    }

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    ctx.drawImage(video, 0, 0);
    canvas.toBlob((blob) => {
      if (!blob) return;
      const reader = new FileReader();
      reader.onloadend = () => {
        const base64data = reader.result.split(",")[1];
        const session = sessionInput.value.trim() || "default";
        fetch(`${API_BASE}/screen-frame`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ session_id: session, image: base64data }),
        })
          .then((res) => {
            if (res.ok) {
              frameCount++;
              indicator.textContent = `\u25cf Sharing (${frameCount} frames)`;
            }
          })
          .catch((err) => {
            console.error("Screen frame send failed:", err);
          });
      };
      reader.readAsDataURL(blob);
    }, "image/jpeg", 0.7);
  }, 2000);
}

function stopCapture() {
  if (captureInterval) {
    clearInterval(captureInterval);
    captureInterval = null;
  }
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = textInput.value.trim();
  if (!text || sendBtn.disabled) return;
  textInput.value = "";
  await sendMessage(text);
});

async function sendMessage(text) {
  const session = sessionInput.value.trim() || "default";

  addMessage(text, "user");
  setStatus("Listening...", "listening");
  disableInput(true);

  let fullResponse = "";
  const assistantMsgId = addMessage("", "assistant");

  try {
    const response = await fetch(`${API_BASE}/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, session }),
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const part of parts) {
        for (const line of part.split("\n")) {
          if (line.startsWith("data: ")) {
            try {
              const event = JSON.parse(line.slice(6));
              handleEvent(event, assistantMsgId);
              if (event.type === "sentence") {
                fullResponse += event.content + " ";
              }
            } catch {
              // skip malformed JSON
            }
          }
        }
      }
    }
  } catch (err) {
    setStatus(`Error: ${err.message}`, "error");
    updateMessage(assistantMsgId, "Sorry, something went wrong.");
  }

  if (fullResponse.trim()) {
    updateMessage(assistantMsgId, fullResponse.trim());
  }
  setStatus("", "");
  disableInput(false);
  textInput.focus();
}

function handleEvent(event, msgId) {
  switch (event.type) {
    case "sentence":
      appendToMessage(msgId, event.content + " ");
      playAudio(event.audio_url);
      break;
    case "done":
      setStatus("Done", "");
      break;
  }
}

function playAudio(audioUrl) {
  setStatus("Speaking...", "speaking");
  const url = `${API_BASE}${audioUrl}`;
  const audio = new Audio(url);
  activeAudio = audio;
  audio.onended = () => {
    setStatus("", "");
    activeAudio = null;
  };
  audio.onerror = () => {
    setStatus("Audio error", "error");
    activeAudio = null;
  };
  audio.play().catch(() => {});
}

function addMessage(text, role) {
  const div = document.createElement("div");
  div.className = `message ${role}`;
  div.innerHTML =
    `<div class="sender">${role === "user" ? "You" : "Assistant"}</div>` +
    `<div class="content">${escapeHtml(text) || "..."}</div>`;
  chatBox.appendChild(div);
  chatBox.scrollTop = chatBox.scrollHeight;
  return chatBox.children.length - 1;
}

function updateMessage(index, text) {
  const msg = chatBox.children[index];
  if (msg) {
    msg.querySelector(".content").textContent = text;
    chatBox.scrollTop = chatBox.scrollHeight;
  }
}

function appendToMessage(index, text) {
  const msg = chatBox.children[index];
  if (msg) {
    const content = msg.querySelector(".content");
    content.textContent += text;
    chatBox.scrollTop = chatBox.scrollHeight;
  }
}

function setStatus(text, cls) {
  statusBar.textContent = text;
  statusBar.className = "status-bar" + (cls ? " " + cls : "");
}

function disableInput(disabled) {
  sendBtn.disabled = disabled;
  textInput.disabled = disabled;
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}
