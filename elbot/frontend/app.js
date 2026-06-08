/* ═══════════════════════════════════════════════════════════════════════════
   Company RAG Chatbot — Frontend Logic
   ═══════════════════════════════════════════════════════════════════════════ */

(() => {
    "use strict";

    // ── Configuration ────────────────────────────────────────────────────
    const API_BASE = window.location.origin;
    const ENDPOINTS = {
        chat: `${API_BASE}/chat`,
        health: `${API_BASE}/health`,
    };

    // ── DOM references ───────────────────────────────────────────────────
    const $messages = document.getElementById("chatMessages");
    const $input = document.getElementById("userInput");
    const $btnSend = document.getElementById("btnSend");
    const $btnClear = document.getElementById("btnClear");
    const $statusBadge = document.getElementById("statusBadge");
    const $statusDot = document.querySelector(".status-dot");

    // ── State ────────────────────────────────────────────────────────────
    let isProcessing = false;
    let messageHistory = [];
    const sessionId = "sess-" + Math.random().toString(36).substring(2, 15) + Date.now().toString(36);
    let greetingTimeoutId = null;
    let greetingTypingId = null;

    // ── Initialisation ───────────────────────────────────────────────────
    function init() {
        renderWelcome();
        triggerInitialGreeting();
        bindEvents();
        checkHealth();
        $input.focus();
    }

    function triggerInitialGreeting() {
        if (greetingTimeoutId) clearTimeout(greetingTimeoutId);
        if (greetingTypingId) removeTyping(greetingTypingId);

        greetingTypingId = showTyping();
        greetingTimeoutId = setTimeout(() => {
            if (greetingTypingId) {
                removeTyping(greetingTypingId);
                greetingTypingId = null;
            }
            appendMessage("bot", "Hi, I'm Eva, Elementz Virtual Assistant. How can I help you today?");
            greetingTimeoutId = null;
        }, 800);
    }

    // ── Health check ─────────────────────────────────────────────────────
    async function checkHealth() {
        try {
            const res = await fetch(ENDPOINTS.health);
            const data = await res.json();
            if (data.status === "healthy" && data.indexed) {
                setStatus("online", `Online · ${data.chunks} chunks indexed`);
            } else {
                setStatus("warning", "Indexing…");
                setTimeout(checkHealth, 3000);
            }
        } catch {
            setStatus("offline", "Offline — server unreachable");
            setTimeout(checkHealth, 5000);
        }
    }

    function setStatus(state, text) {
        if (!$statusBadge) return;
        let $dot = document.createElement("span");
        $dot.className = `status-dot ${state}`;
        $statusBadge.innerHTML = "";
        $statusBadge.appendChild($dot);
        $statusBadge.appendChild(document.createTextNode(` ${text}`));
    }

    // ── Welcome screen (clean chat) ────────────────────────────────────
    function renderWelcome() {
        $messages.innerHTML = "";
    }

    // ── Events ───────────────────────────────────────────────────────────
    function bindEvents() {
        $btnSend.addEventListener("click", sendMessage);
        $btnClear.addEventListener("click", clearChat);

        $input.addEventListener("input", () => {
            autoResize();
            $btnSend.disabled = !$input.value.trim();
        });

        $input.addEventListener("keydown", (e) => {
            if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                if ($input.value.trim()) sendMessage();
            }
        });
    }

    function autoResize() {
        $input.style.height = "auto";
        $input.style.height = Math.min($input.scrollHeight, 120) + "px";
    }

    // ── Send message ─────────────────────────────────────────────────────
    async function sendMessage() {
        const text = $input.value.trim();
        if (!text || isProcessing) return;

        // Abort initial greeting if still pending
        if (greetingTimeoutId) {
            clearTimeout(greetingTimeoutId);
            greetingTimeoutId = null;
        }
        if (greetingTypingId) {
            removeTyping(greetingTypingId);
            greetingTypingId = null;
        }

        // Render user bubble
        appendMessage("user", text);
        $input.value = "";
        $input.style.height = "auto";
        $btnSend.disabled = true;
        isProcessing = true;

        // Show typing indicator
        const typingId = showTyping();

        try {
            const res = await fetch(ENDPOINTS.chat, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ message: text, session_id: sessionId }),
            });

            removeTyping(typingId);

            if (!res.ok) {
                const err = await res.json().catch(() => ({}));
                throw new Error(err.detail || `Server error (${res.status})`);
            }

            const data = await res.json();
            appendMessage("bot", data.answer, data.sources);
        } catch (err) {
            removeTyping(typingId);
            appendMessage("bot", `⚠️ ${err.message}`);
        } finally {
            isProcessing = false;
            $btnSend.disabled = !$input.value.trim();
            $input.focus();
        }
    }

    // ── Render a message bubble ──────────────────────────────────────────
    function appendMessage(role, text, sources = []) {
        const time = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
        const iconSVG = role === "bot"
            ? `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 2a4 4 0 0 1 4 4v2a4 4 0 0 1-8 0V6a4 4 0 0 1 4-4Z"/><path d="M20 21v-2a4 4 0 0 0-3-3.87M4 21v-2a4 4 0 0 1 3-3.87"/></svg>`
            : `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>`;

        const el = document.createElement("div");
        el.className = `message ${role}`;

        let sourcesHTML = "";

        el.innerHTML = `
            <div class="message-icon">${iconSVG}</div>
            <div>
                <div class="bubble">${formatText(text)}</div>
                ${sourcesHTML}
                <span class="message-time">${time}</span>
            </div>
        `;

        $messages.appendChild(el);
        scrollToBottom();
        messageHistory.push({ role, text, time });
    }

    // ── Typing indicator ─────────────────────────────────────────────────
    function showTyping() {
        const id = `typing-${Date.now()}`;
        const el = document.createElement("div");
        el.className = "message bot";
        el.id = id;
        el.innerHTML = `
            <div class="message-icon">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
                    <path d="M12 2a4 4 0 0 1 4 4v2a4 4 0 0 1-8 0V6a4 4 0 0 1 4-4Z"/>
                    <path d="M20 21v-2a4 4 0 0 0-3-3.87M4 21v-2a4 4 0 0 1 3-3.87"/>
                </svg>
            </div>
            <div class="bubble">
                <div class="typing-indicator">
                    <span></span><span></span><span></span>
                </div>
            </div>
        `;
        $messages.appendChild(el);
        scrollToBottom();
        return id;
    }

    function removeTyping(id) {
        const el = document.getElementById(id);
        if (el) el.remove();
    }

    // ── Clear chat ───────────────────────────────────────────────────────
    function clearChat() {
        messageHistory = [];
        renderWelcome();
        triggerInitialGreeting();
    }

    // ── Utilities ────────────────────────────────────────────────────────
    function scrollToBottom() {
        requestAnimationFrame(() => {
            $messages.scrollTop = $messages.scrollHeight;
        });
    }

    function escapeHTML(str) {
        const div = document.createElement("div");
        div.textContent = str;
        return div.innerHTML;
    }

    function formatText(text) {
        // Basic markdown-lite: bold, code, newlines
        return escapeHTML(text)
            .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
            .replace(/`(.*?)`/g, "<code>$1</code>")
            .replace(/\n/g, "<br>");
    }

    // ── Global helper for source toggle ──────────────────────────────────
    window.toggleSources = function (id, btn) {
        const list = document.getElementById(id);
        if (!list) return;
        const isOpen = list.classList.toggle("open");
        btn.classList.toggle("open", isOpen);
    };

    // ── Boot ─────────────────────────────────────────────────────────────
    document.addEventListener("DOMContentLoaded", init);
})();
