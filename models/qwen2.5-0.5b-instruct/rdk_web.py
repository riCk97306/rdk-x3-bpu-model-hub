"""Offline IP-Based ChatGPT-Style Web UI for Qwen2.5-0.5B on RDK X3 BPU.

Runs directly on the RDK X3 (`0.0.0.0:8080`), accessible from any browser on Wi-Fi/Ethernet.
Supports BOTH HTTP and HTTPS (TLS auto-detected via MSG_PEEK on port 8080) so mobile
browsers that auto-upgrade to https:// never fail with 'Secure connection failed'.
Features:
  - Crisp ChatGPT-style light interface with smooth animations
  - Top-bar S=1 / S=8 / S=64 BPU Bucket Switcher with instant visual feedback & async reload
  - Live SSE token streaming with Markdown + code copy blocks
  - Incremental prefix KV-cache reuse across turns via `qwen_rdk_engine --mode repl`
  - Persistent SQLite conversation history saved on RDK X3 (`chats/history.db`)
"""

from __future__ import annotations

import argparse
import json
import socket
import sqlite3
import ssl
import subprocess
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

from rdk_chat import format_chatml, load_tokenizer


HTML_UI = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1" />
<title>Qwen RDK • BPU Chat</title>
<style>
  :root {
    --bg: #ffffff;
    --sidebar: #f9f9f9;
    --sidebar-hover: #efefef;
    --sidebar-active: #eaeaea;
    --border: #ebebeb;
    --border-strong: #dedede;
    --text: #0d0d0d;
    --muted: #6b6b6b;
    --subtle: #9a9a9a;
    --user-bg: #f4f4f4;
    --code-bg: #f6f8fa;
    --accent: #0d0d0d;
    --green: #10a37f;
    --amber: #d97706;
    --blue: #2563eb;
  }
  * { box-sizing: border-box; }
  html, body {
    height: 100%; margin: 0; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .app { display: flex; height: 100dvh; overflow: hidden; }

  /* Sidebar */
  .sidebar {
    width: 260px; min-width: 260px; background: var(--sidebar); border-right: 1px solid var(--border);
    display: flex; flex-direction: column; transition: transform .25s cubic-bezier(.16,1,.3,1); z-index: 40;
  }
  .sidebar.collapsed { display: none; }
  .sb-top {
    height: 52px; padding: 8px 12px; display: flex; align-items: center; justify-content: space-between;
  }
  .brand { display: flex; align-items: center; gap: 8px; font-weight: 600; font-size: 15px; color: var(--text); }
  .icon-btn {
    border: none; background: transparent; color: var(--muted); border-radius: 8px;
    width: 34px; height: 34px; cursor: pointer; display: inline-flex; align-items: center; justify-content: center;
    font-size: 16px; transition: background .15s ease, color .15s ease, transform .12s ease;
  }
  .icon-btn:hover { background: var(--sidebar-hover); color: var(--text); }
  .icon-btn:active { transform: scale(0.94); }
  .sb-actions { padding: 4px 8px 10px; display: flex; flex-direction: column; gap: 2px; }
  .sb-action-btn {
    display: flex; align-items: center; gap: 10px; width: 100%; border: none; background: transparent;
    padding: 9px 10px; border-radius: 10px; color: var(--text); font-size: 14px; cursor: pointer; text-align: left;
    transition: background .15s ease;
  }
  .sb-action-btn:hover { background: var(--sidebar-hover); }
  .sb-search {
    margin: 0 10px 8px; padding: 7px 10px; border-radius: 8px; border: 1px solid var(--border-strong);
    background: #fff; font-size: 13px; color: var(--text); outline: none; display: none;
  }
  .sb-search.show { display: block; animation: fadeIn .18s ease; }
  .sb-label { padding: 8px 16px 6px; font-size: 12px; font-weight: 500; color: var(--muted); }
  .chat-list { flex: 1; overflow-y: auto; padding: 0 8px 10px; display: flex; flex-direction: column; gap: 2px; }
  .chat-item {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    padding: 8px 10px; border-radius: 10px; cursor: pointer; color: var(--text); font-size: 13.5px;
    transition: background .14s ease;
  }
  .chat-item:hover { background: var(--sidebar-hover); }
  .chat-item.active { background: var(--sidebar-active); font-weight: 500; }
  .chat-title { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; }
  .chat-del {
    opacity: 0; border: none; background: transparent; color: var(--muted); cursor: pointer;
    padding: 2px 6px; border-radius: 6px; font-size: 13px; transition: opacity .15s ease, color .15s ease;
  }
  .chat-item:hover .chat-del { opacity: 1; }
  .chat-del:hover { color: #dc2626; background: rgba(220,38,38,0.08); }
  .sb-footer { padding: 10px 12px; border-top: 1px solid var(--border); display: flex; align-items: center; gap: 10px; }
  .avatar {
    width: 30px; height: 30px; border-radius: 50%; background: #1f2937; color: #fff;
    font-size: 11px; font-weight: 700; display: flex; align-items: center; justify-content: center; flex-shrink: 0;
  }
  .sb-meta { font-size: 12px; line-height: 1.35; overflow: hidden; }
  .sb-meta b { display: block; font-size: 13px; color: var(--text); }
  .sb-meta span { color: var(--muted); white-space: nowrap; text-overflow: ellipsis; overflow: hidden; display: block; }

  /* Main Area */
  .main { flex: 1; display: flex; flex-direction: column; min-width: 0; position: relative; background: var(--bg); }
  .topbar {
    height: 54px; padding: 8px 14px; display: flex; align-items: center; justify-content: space-between; gap: 8px;
    position: relative; z-index: 30;
  }
  .topbar-left { display: flex; align-items: center; gap: 6px; position: relative; }
  .model-trigger {
    display: inline-flex; align-items: center; gap: 6px; border: none; background: transparent;
    padding: 7px 11px; border-radius: 10px; font-size: 16px; font-weight: 600; color: var(--text); cursor: pointer;
    transition: background .15s ease;
    -webkit-tap-highlight-color: transparent;
  }
  .model-trigger:hover { background: var(--sidebar-hover); }
  .model-trigger small { font-size: 13px; font-weight: 500; color: var(--muted); }
  .chev { transition: transform .22s cubic-bezier(.16,1,.3,1); }
  .model-trigger.open .chev { transform: rotate(180deg); }

  .model-popover {
    position: absolute; top: 48px; left: 0; width: 315px; max-width: calc(100vw - 24px);
    background: #fff; border: 1px solid var(--border-strong);
    border-radius: 16px; box-shadow: 0 12px 34px rgba(0,0,0,0.12); padding: 8px;
    z-index: 60;
    opacity: 0; transform: translateY(-8px) scale(0.97); pointer-events: none;
    transition: opacity .18s cubic-bezier(.16,1,.3,1), transform .18s cubic-bezier(.16,1,.3,1);
    transform-origin: top left;
  }
  .model-popover.open {
    opacity: 1; transform: translateY(0) scale(1); pointer-events: auto;
  }
  .opt-row {
    display: flex; align-items: flex-start; justify-content: space-between; gap: 10px;
    padding: 10px 12px; border-radius: 10px; cursor: pointer; border: none; background: transparent; width: 100%; text-align: left;
    transition: background .14s ease, transform .1s ease;
    -webkit-tap-highlight-color: transparent;
  }
  .opt-row:hover { background: var(--sidebar-hover); }
  .opt-row:active { transform: scale(0.985); }
  .opt-row.active { background: #f1f5f9; }
  .opt-title { font-size: 14px; font-weight: 600; color: var(--text); display: block; }
  .opt-desc { font-size: 12px; color: var(--muted); display: block; margin-top: 2px; }
  .opt-check { color: var(--green); font-weight: 700; font-size: 15px; margin-top: 2px; }
  .pop-div { height: 1px; background: var(--border); margin: 6px 4px; }
  .pop-extra { padding: 7px 10px; display: flex; align-items: center; justify-content: space-between; font-size: 13px; color: var(--text); }
  .pop-extra select {
    border: 1px solid var(--border-strong); border-radius: 8px; padding: 4px 8px; background: #fff; font-size: 12.5px; color: var(--text);
  }
  .topbar-right { display: flex; align-items: center; gap: 8px; }
  .status-pill {
    display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px; border-radius: 999px;
    background: var(--sidebar); border: 1px solid var(--border); font-size: 12px; color: var(--muted);
    transition: all .2s ease;
  }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--green); transition: background .2s ease; }
  .dot.busy { background: var(--amber); animation: pulse 1s infinite; }

  /* Loading Progress Bar & Toast */
  .progress-line {
    height: 2px; width: 100%; background: transparent; overflow: hidden; position: relative;
  }
  .progress-line.active::after {
    content: ""; position: absolute; left: -40%; top: 0; bottom: 0; width: 40%;
    background: linear-gradient(90deg, transparent, var(--text), transparent);
    animation: slideBar 1.1s infinite ease-in-out;
  }
  .toast {
    position: fixed; top: 64px; left: 50%; transform: translateX(-50%) translateY(-10px);
    background: #111827; color: #fff; padding: 8px 16px; border-radius: 999px; font-size: 13px; font-weight: 500;
    box-shadow: 0 8px 24px rgba(0,0,0,0.18); z-index: 80; opacity: 0; pointer-events: none;
    transition: opacity .22s ease, transform .22s ease;
  }
  .toast.show { opacity: 1; transform: translateX(-50%) translateY(0); }

  /* Chat / Welcome layout */
  .scroll-area {
    flex: 1; overflow-y: auto; display: flex; flex-direction: column; padding: 12px 16px 20px; scroll-behavior: smooth;
  }
  .welcome-wrap {
    margin: auto; width: 100%; max-width: 720px; display: flex; flex-direction: column; align-items: center;
    padding-bottom: 48px; animation: fadeUp .35s cubic-bezier(.16,1,.3,1);
  }
  .welcome-title {
    font-size: 28px; font-weight: 500; letter-spacing: -0.02em; margin: 0 0 24px; text-align: center; color: var(--text);
  }
  .quick-pills {
    display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; margin-top: 16px;
  }
  .quick-pill {
    border: 1px solid var(--border-strong); background: #fff; color: var(--muted); border-radius: 999px;
    padding: 6px 13px; font-size: 12.5px; cursor: pointer;
    transition: background .15s ease, color .15s ease, transform .15s ease, border-color .15s ease;
  }
  .quick-pill:hover { background: var(--sidebar); color: var(--text); border-color: #c5c5c5; transform: translateY(-1px); }

  .thread { width: 100%; max-width: 740px; margin: 0 auto; display: flex; flex-direction: column; gap: 22px; padding-top: 8px; }
  .msg-row { display: flex; flex-direction: column; width: 100%; animation: msgIn .24s cubic-bezier(.16,1,.3,1); }
  .msg-row.user { align-items: flex-end; }
  .msg-row.user .msg-bubble {
    background: var(--user-bg); color: var(--text); border-radius: 22px; padding: 10px 18px;
    max-width: 78%; font-size: 15px; line-height: 1.55; white-space: pre-wrap; word-break: break-word;
  }
  .msg-row.assistant .msg-bubble {
    background: transparent; color: var(--text); padding: 2px 2px; font-size: 15.5px; line-height: 1.65; width: 100%;
    word-break: break-word;
  }
  .msg-actions {
    display: flex; align-items: center; gap: 10px; margin-top: 6px; font-size: 12px; color: var(--subtle);
  }
  .mini-btn {
    border: none; background: transparent; color: var(--muted); cursor: pointer; padding: 3px 6px;
    border-radius: 6px; font-size: 12px; display: inline-flex; align-items: center; gap: 4px;
    transition: background .14s ease, color .14s ease;
  }
  .mini-btn:hover { background: var(--sidebar-hover); color: var(--text); }

  /* Animated Thinking Dots */
  .thinking-dots { display: inline-flex; align-items: center; gap: 5px; padding: 6px 2px; }
  .thinking-dots span {
    width: 7px; height: 7px; border-radius: 50%; background: #8e8e8e;
    animation: bounceDot 1.2s infinite ease-in-out both;
  }
  .thinking-dots span:nth-child(2) { animation-delay: .16s; }
  .thinking-dots span:nth-child(3) { animation-delay: .32s; }

  .code-wrap { margin: 12px 0; border-radius: 12px; border: 1px solid var(--border-strong); background: var(--code-bg); overflow: hidden; }
  .code-head {
    display: flex; justify-content: space-between; align-items: center; padding: 6px 12px;
    background: #eef1f4; font-size: 12px; color: var(--muted); border-bottom: 1px solid var(--border);
  }
  .copy-btn {
    background: #fff; border: 1px solid var(--border-strong); color: var(--text);
    border-radius: 6px; padding: 2px 8px; font-size: 11.5px; cursor: pointer;
    transition: background .12s ease;
  }
  .copy-btn:hover { background: var(--sidebar-hover); }
  pre { margin: 0; padding: 12px 14px; overflow-x: auto; font-size: 13.5px; line-height: 1.5; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color: #111827; }
  code.inline { background: #f0f0f0; padding: 1.5px 6px; border-radius: 5px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 13.5px; }

  /* Floating Pill Composer */
  .composer-footer { padding: 4px 16px 14px; background: var(--bg); }
  .composer-box {
    width: 100%; max-width: 740px; margin: 0 auto; background: #fff;
    border: 1px solid var(--border-strong); border-radius: 28px;
    box-shadow: 0 3px 14px rgba(0,0,0,0.05); padding: 8px 10px 8px 14px;
    display: flex; align-items: flex-end; gap: 8px;
    transition: border-color .18s ease, box-shadow .18s ease;
  }
  .composer-box:focus-within { border-color: #bdbdbd; box-shadow: 0 6px 22px rgba(0,0,0,0.08); }
  .plus-btn {
    width: 34px; height: 34px; border-radius: 50%; border: none; background: transparent;
    color: var(--text); font-size: 20px; cursor: pointer; display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
    transition: background .15s ease, transform .12s ease;
  }
  .plus-btn:hover { background: var(--sidebar-hover); }
  .plus-btn:active { transform: scale(0.92); }
  textarea {
    flex: 1; border: none; outline: none; resize: none; background: transparent;
    color: var(--text); font: inherit; font-size: 15px; line-height: 1.45; min-height: 24px; max-height: 180px;
    padding: 5px 0;
  }
  textarea::placeholder { color: #8e8e8e; }
  .badge-btn {
    border: 1px solid var(--border); background: var(--user-bg); color: var(--text); border-radius: 999px;
    padding: 5px 11px; font-size: 12px; font-weight: 600; cursor: pointer; height: 34px; flex-shrink: 0;
    transition: background .15s ease, transform .12s ease;
  }
  .badge-btn:hover { background: var(--sidebar-active); }
  .badge-btn:active { transform: scale(0.95); }
  .send-btn {
    width: 34px; height: 34px; border-radius: 50%; border: none; background: var(--accent); color: #fff;
    font-size: 16px; font-weight: 700; cursor: pointer; display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
    transition: transform .14s ease, background .15s ease;
  }
  .send-btn:hover:not(:disabled) { transform: scale(1.06); }
  .send-btn:active:not(:disabled) { transform: scale(0.92); }
  .send-btn:disabled { background: #d7d7d7; color: #fff; cursor: not-allowed; }
  .disclaimer { max-width: 740px; margin: 7px auto 0; text-align: center; font-size: 11.5px; color: var(--subtle); }
  .backdrop { display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.28); z-index: 35; animation: fadeIn .18s ease; }
  .backdrop.show { display: block; }

  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.3} }
  @keyframes fadeIn { from{opacity:0} to{opacity:1} }
  @keyframes fadeUp { from{opacity:0;transform:translateY(10px)} to{opacity:1;transform:translateY(0)} }
  @keyframes msgIn { from{opacity:0;transform:translateY(6px)} to{opacity:1;transform:translateY(0)} }
  @keyframes bounceDot { 0%,80%,100%{transform:scale(0.6);opacity:.45} 40%{transform:scale(1);opacity:1} }
  @keyframes slideBar { 0%{left:-40%} 100%{left:100%} }

  @media (max-width: 820px) {
    .sidebar { position: fixed; top: 0; bottom: 0; left: 0; transform: translateX(-100%); }
    .sidebar.open { transform: translateX(0); }
    .sidebar.collapsed { display: flex; }
    .chat-del { opacity: 0.7; }
    .msg-row.user .msg-bubble { max-width: 90%; }
  }
</style>
</head>
<body>
<div class="toast" id="toast"></div>
<div class="backdrop" id="backdrop" onclick="toggleSidebar(false)"></div>
<div class="app">
  <aside class="sidebar" id="sidebar">
    <div class="sb-top">
      <div class="brand">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M12 3v18M3 12h18"/></svg>
        <span>Qwen RDK</span>
      </div>
      <div>
        <button class="icon-btn" title="Search chats" onclick="toggleSearch()">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/></svg>
        </button>
        <button class="icon-btn" title="Toggle sidebar" onclick="toggleSidebar()">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M9 3v18"/></svg>
        </button>
      </div>
    </div>
    <div class="sb-actions">
      <button class="sb-action-btn" onclick="createNewChat()">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>
        New chat
      </button>
    </div>
    <input class="sb-search" id="searchInput" placeholder="Search saved chats..." oninput="filterChats()" />
    <div class="sb-label">Recents</div>
    <div class="chat-list" id="chatList"></div>
    <div class="sb-footer">
      <div class="avatar">RDK</div>
      <div class="sb-meta">
        <b>RDK X3 • 4 GB</b>
        <span id="hostInfo">Connecting...</span>
      </div>
    </div>
  </aside>

  <main class="main">
    <header class="topbar">
      <div class="topbar-left" id="switcherWrap">
        <button class="icon-btn" id="openSbBtn" onclick="toggleSidebar()" title="Sidebar">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M9 3v18"/></svg>
        </button>
        <button type="button" class="model-trigger" id="modelTrigger">
          <span id="triggerLabel">Qwen2.5 <small id="triggerSub">S=8</small></span>
          <svg class="chev" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="m6 9 6 6 6-6"/></svg>
        </button>
        <div class="model-popover" id="modelPopover">
          <button type="button" class="opt-row" data-bucket="s8">
            <div>
              <span class="opt-title">S=8 • Unified Hybrid</span>
              <span class="opt-desc">Recommended • 55 tok/s prefill, ~8–10 tok/s decode, 90.5% acc</span>
            </div>
            <span class="opt-check" id="chk_s8">✓</span>
          </button>
          <button type="button" class="opt-row" data-bucket="s1">
            <div>
              <span class="opt-title">S=1 • Fast Decode</span>
              <span class="opt-desc">~10.3 tok/s decode, 13.5 tok/s prefill, minimal padding</span>
            </div>
            <span class="opt-check" id="chk_s1"></span>
          </button>
          <button type="button" class="opt-row" data-bucket="s64">
            <div>
              <span class="opt-title">S=64 • Max Accuracy</span>
              <span class="opt-desc">97.6% acc, 138 tok/s prefill, slow decode (~2 tok/s)</span>
            </div>
            <span class="opt-check" id="chk_s64"></span>
          </button>
          <div class="pop-div"></div>
          <label class="pop-extra" style="cursor:pointer">
            <span>Speculative Decode (S=8)</span>
            <input type="checkbox" id="specToggle" />
          </label>
          <label class="pop-extra" style="cursor:pointer" title="Automatically extend past token limit if reply is still incomplete">
            <span>Adaptive Full Reply</span>
            <input type="checkbox" id="adaptiveToggle" checked />
          </label>
          <div class="pop-extra">
            <span>Max tokens</span>
            <select id="maxTokensSelect">
              <option value="0">Adaptive (Auto)</option>
              <option value="128">128</option>
              <option value="256" selected>256</option>
              <option value="512">512</option>
              <option value="1024">1024</option>
            </select>
          </div>
        </div>
      </div>

      <div class="topbar-right">
        <div class="status-pill">
          <span class="dot" id="statusDot"></span>
          <span id="statusText">Ready</span>
        </div>
      </div>
    </header>
    <div class="progress-line" id="progressLine"></div>

    <div class="scroll-area" id="scrollArea"></div>
    <div class="composer-footer" id="bottomFooter" style="display:none"></div>
  </main>
</div>

<script>
let currentChatId = null;
let currentBucket = "s8";
let currentSpec = false;
let currentMaxTok = 256;
let currentAdaptive = true;
let isGenerating = false;
let isSwitching = false;
let allChats = [];
let currentMessages = [];
let toastTimer = null;

function escHtml(s) {
  return s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

function showToast(msg, ms = 2600) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), ms);
}

function copyText(text, btn, origLabel) {
  const done = () => {
    if (btn) { btn.textContent = "Copied"; setTimeout(() => btn.textContent = origLabel, 1200); }
  };
  if (navigator.clipboard && window.isSecureContext) {
    navigator.clipboard.writeText(text).then(done).catch(() => fallbackCopy(text, done));
  } else {
    fallbackCopy(text, done);
  }
}

function fallbackCopy(text, cb) {
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.left = "-9999px";
  document.body.appendChild(ta);
  ta.select();
  try { document.execCommand("copy"); } catch(e) {}
  document.body.removeChild(ta);
  if (cb) cb();
}

function renderMarkdown(text) {
  const parts = text.split(/(```[\s\S]*?```)/g);
  return parts.map(part => {
    if (part.startsWith("```") && part.endsWith("```")) {
      const inner = part.slice(3, -3);
      const nl = inner.indexOf("\n");
      const lang = nl >= 0 ? inner.slice(0, nl).trim() : "code";
      const code = nl >= 0 ? inner.slice(nl + 1) : inner;
      const cid = "c_" + Math.random().toString(36).slice(2, 9);
      return `<div class="code-wrap"><div class="code-head"><span>${escHtml(lang || "code")}</span><button class="copy-btn" onclick="copyCode('${cid}', this)">Copy</button></div><pre id="${cid}">${escHtml(code)}</pre></div>`;
    }
    let html = escHtml(part);
    html = html.replace(/`([^`\n]+)`/g, '<code class="inline">$1</code>');
    html = html.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/\n/g, '<br/>');
    return html;
  }).join("");
}

function copyCode(id, btn) {
  const el = document.getElementById(id);
  if (el) copyText(el.innerText, btn, "Copy");
}

function composerHTML() {
  return `
    <div class="composer-box">
      <button type="button" class="plus-btn" title="New chat" onclick="createNewChat()">+</button>
      <textarea id="promptInput" rows="1" placeholder="Ask Qwen anything..." onkeydown="onKeyDown(event)" oninput="autoGrow(this)"></textarea>
      <button type="button" class="badge-btn" onclick="openPopover(event)" title="Switch S=1 / S=8 / S=64">${currentBucket.toUpperCase()} ▾</button>
      <button type="button" class="send-btn" id="sendBtn" onclick="sendMessage()" ${(isGenerating || isSwitching) ? "disabled" : ""} title="Send">↑</button>
    </div>
    <div class="disclaimer">Qwen2.5-0.5B runs offline on RDK X3 BPU (${currentBucket.toUpperCase()}) • All chats saved locally on RDK</div>
  `;
}

function autoGrow(el) {
  el.style.height = "auto";
  el.style.height = Math.min(el.scrollHeight, 180) + "px";
}

function toggleSidebar(force) {
  const sb = document.getElementById("sidebar");
  const bd = document.getElementById("backdrop");
  if (window.innerWidth <= 820) {
    const open = force !== undefined ? force : !sb.classList.contains("open");
    sb.classList.toggle("open", open);
    bd.classList.toggle("show", open);
  } else {
    sb.classList.toggle("collapsed");
  }
}

function toggleSearch() {
  const inp = document.getElementById("searchInput");
  inp.classList.toggle("show");
  if (inp.classList.contains("show")) inp.focus();
  else { inp.value = ""; filterChats(); }
}

function openPopover(e) {
  if (e) e.stopPropagation();
  const pop = document.getElementById("modelPopover");
  const trig = document.getElementById("modelTrigger");
  const willOpen = !pop.classList.contains("open");
  pop.classList.toggle("open", willOpen);
  trig.classList.toggle("open", willOpen);
}

function closePopover() {
  document.getElementById("modelPopover").classList.remove("open");
  document.getElementById("modelTrigger").classList.remove("open");
}

function setStatus(text) {
  const busy = isGenerating || isSwitching;
  document.getElementById("statusText").textContent = text;
  document.getElementById("statusDot").className = busy ? "dot busy" : "dot";
  document.getElementById("progressLine").className = busy ? "progress-line active" : "progress-line";
  const btn = document.getElementById("sendBtn");
  if (btn) btn.disabled = busy;
}

function updateBucketUI(bucket, spec, maxTok, adaptive) {
  currentBucket = bucket;
  currentSpec = !!spec;
  currentMaxTok = (maxTok === undefined || maxTok === null) ? 256 : maxTok;
  const isAuto = (currentMaxTok === 0);
  if (adaptive !== undefined) currentAdaptive = isAuto ? true : !!adaptive;
  else if (isAuto) currentAdaptive = true;

  const limText = isAuto ? "Adaptive" : (currentAdaptive ? `${currentMaxTok}+` : `${currentMaxTok}`);
  document.getElementById("triggerSub").textContent = bucket.toUpperCase() + (spec && bucket === "s8" ? " + Spec" : "") + ` • ${limText}`;
  for (const b of ["s1", "s8", "s64"]) {
    const row = document.querySelector(`.opt-row[data-bucket="${b}"]`);
    const chk = document.getElementById(`chk_${b}`);
    if (row) row.classList.toggle("active", b === bucket);
    if (chk) chk.textContent = (b === bucket) ? "✓" : "";
  }
  const st = document.getElementById("specToggle");
  st.checked = currentSpec;
  st.disabled = (bucket !== "s8");
  const at = document.getElementById("adaptiveToggle");
  if (at) {
    at.checked = currentAdaptive;
    at.disabled = isAuto;
  }
  document.getElementById("maxTokensSelect").value = String(currentMaxTok);
  const badge = document.querySelector(".badge-btn");
  if (badge) badge.textContent = bucket.toUpperCase() + " ▾";
  const disc = document.querySelector(".disclaimer");
  if (disc) disc.textContent = `Qwen2.5-0.5B runs offline on RDK X3 BPU (${bucket.toUpperCase()}) • All chats saved locally on RDK`;
}

async function fetchStatus() {
  try {
    const r = await fetch("/api/status");
    const d = await r.json();
    isSwitching = !!d.loading;
    updateBucketUI(d.bucket, d.spec_ngram, d.max_tokens, d.adaptive);
    document.getElementById("hostInfo").textContent = `${d.free_ram_mb} MB free • ${d.ips[0] || ""}`;
    if (d.loading) {
      const tb = (d.target_bucket || d.bucket || "").toUpperCase();
      setStatus(`Loading ${tb} (${d.loading_elapsed_s || 0}s)...`);
    } else if (isGenerating) {
      setStatus("Generating...");
    } else {
      setStatus("Ready");
    }
    return d;
  } catch (err) {
    setStatus("Offline");
    return null;
  }
}

function filterChats() {
  const q = (document.getElementById("searchInput").value || "").toLowerCase();
  const el = document.getElementById("chatList");
  el.innerHTML = "";
  for (const ch of allChats) {
    if (q && !(ch.title || "").toLowerCase().includes(q)) continue;
    const row = document.createElement("div");
    row.className = "chat-item" + (ch.id === currentChatId ? " active" : "");
    row.onclick = () => openChat(ch.id);
    const t = document.createElement("span");
    t.className = "chat-title";
    t.textContent = ch.title || "New Chat";
    const del = document.createElement("button");
    del.className = "chat-del";
    del.textContent = "✕";
    del.onclick = async (e) => {
      e.stopPropagation();
      await fetch(`/api/chats/${ch.id}`, { method: "DELETE" });
      if (currentChatId === ch.id) { currentChatId = null; currentMessages = []; renderView(); }
      await loadChats();
    };
    row.appendChild(t);
    row.appendChild(del);
    el.appendChild(row);
  }
}

async function loadChats() {
  const r = await fetch("/api/chats");
  allChats = await r.json();
  filterChats();
}

async function createNewChat() {
  if (isGenerating || isSwitching) return;
  const r = await fetch("/api/chats", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({ bucket: currentBucket }) });
  const ch = await r.json();
  currentChatId = ch.id;
  currentMessages = [];
  renderView();
  await loadChats();
  toggleSidebar(false);
  const inp = document.getElementById("promptInput");
  if (inp) inp.focus();
}

async function openChat(id) {
  if (isGenerating || isSwitching) return;
  const r = await fetch(`/api/chats/${id}`);
  if (!r.ok) return;
  const ch = await r.json();
  currentChatId = ch.id;
  currentMessages = ch.messages || [];
  try { history.replaceState(null, "", `?chat=${encodeURIComponent(ch.id)}`); } catch (e) {}
  renderView();
  filterChats();
  toggleSidebar(false);
}

function usePrompt(txt) {
  const inp = document.getElementById("promptInput");
  if (inp) { inp.value = txt; autoGrow(inp); sendMessage(); }
}

function renderView() {
  const area = document.getElementById("scrollArea");
  const footer = document.getElementById("bottomFooter");
  if (!currentMessages.length) {
    footer.style.display = "none";
    footer.innerHTML = "";
    area.innerHTML = `
      <div class="welcome-wrap">
        <h1 class="welcome-title">What's on your mind today?</h1>
        ${composerHTML()}
        <div class="quick-pills">
          <button type="button" class="quick-pill" onclick="usePrompt('Explain edge AI on a BPU in two sentences.')">Explain Edge AI</button>
          <button type="button" class="quick-pill" onclick="usePrompt('Write a clean C++ ESP32 WiFi scan function.')">ESP32 WiFi Code</button>
          <button type="button" class="quick-pill" onclick="usePrompt('Solve step by step: 3x + 7 = 25')">Solve 3x + 7 = 25</button>
        </div>
      </div>
    `;
    return;
  }
  area.innerHTML = `<div class="thread" id="thread"></div>`;
  footer.style.display = "block";
  footer.innerHTML = composerHTML();
  for (const m of currentMessages) {
    appendMessageDOM(m.role, m.content, m.meta || "");
  }
  area.scrollTop = area.scrollHeight;
}

function appendMessageDOM(role, content, meta, thinking = false) {
  let thread = document.getElementById("thread");
  if (!thread) {
    const area = document.getElementById("scrollArea");
    const footer = document.getElementById("bottomFooter");
    area.innerHTML = `<div class="thread" id="thread"></div>`;
    footer.style.display = "block";
    footer.innerHTML = composerHTML();
    thread = document.getElementById("thread");
  }
  const row = document.createElement("div");
  row.className = "msg-row " + role;
  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  if (thinking) {
    bubble.innerHTML = '<div class="thinking-dots"><span></span><span></span><span></span></div>';
  } else {
    bubble.innerHTML = role === "user" ? escHtml(content) : renderMarkdown(content);
  }
  row.appendChild(bubble);

  let metaSpan = null;
  if (role === "assistant") {
    const act = document.createElement("div");
    act.className = "msg-actions";
    const copyEl = document.createElement("button");
    copyEl.type = "button";
    copyEl.className = "mini-btn";
    copyEl.textContent = "Copy";
    copyEl.onclick = () => copyText(bubble.innerText, copyEl, "Copy");
    metaSpan = document.createElement("span");
    metaSpan.textContent = meta || "";
    act.appendChild(copyEl);
    act.appendChild(metaSpan);
    row.appendChild(act);
  }
  thread.appendChild(row);
  const area = document.getElementById("scrollArea");
  area.scrollTop = area.scrollHeight;
  return { bubble, metaSpan };
}

async function applyModeRequest(bucket, spec, maxTok, adaptive) {
  if (isGenerating || isSwitching) {
    showToast("Wait for current operation to finish");
    return;
  }
  const effAdaptive = (maxTok === 0) ? true : !!adaptive;
  const bucketChanged = (bucket !== currentBucket || spec !== currentSpec);
  isSwitching = true;
  updateBucketUI(bucket, spec, maxTok, effAdaptive);
  setStatus(bucketChanged ? `Loading ${bucket.toUpperCase()}...` : "Updating...");
  if (bucketChanged) {
    showToast(`Switching BPU to ${bucket.toUpperCase()} (~10–18s)...`, 12000);
  }
  try {
    const r = await fetch("/api/mode", {
      method: "POST",
      headers: {"Content-Type":"application/json"},
      body: JSON.stringify({ bucket, spec_ngram: spec, max_tokens: maxTok, adaptive: effAdaptive })
    });
    const res = await r.json();
    if (!r.ok) {
      showToast("Error: " + (res.error || "Switch failed"), 4000);
      return;
    }
    if (!res.loading) {
      const lbl = (maxTok === 0) ? "Adaptive (Auto)" : (effAdaptive ? `target ${maxTok}+ (adaptive)` : `strict ${maxTok} tok`);
      showToast(`Updated: ${bucket.toUpperCase()}, ${lbl}`, 2200);
      return;
    }
    while (true) {
      await new Promise(ok => setTimeout(ok, 450));
      const st = await fetchStatus();
      if (!st) break;
      if (!st.loading) {
        if (st.last_error) {
          showToast("Switch error: " + st.last_error, 4500);
        } else {
          showToast(`Switched to ${st.bucket.toUpperCase()} ready!`, 2500);
        }
        break;
      }
    }
  } catch (err) {
    showToast("Network error switching bucket", 3500);
  } finally {
    isSwitching = false;
    await fetchStatus();
  }
}

function onKeyDown(e) {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
}

async function sendMessage() {
  if (isGenerating || isSwitching) return;
  const inp = document.getElementById("promptInput");
  if (!inp) return;
  const text = inp.value.trim();
  if (!text) return;

  if (!currentChatId) {
    const r = await fetch("/api/chats", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({ bucket: currentBucket }) });
    const ch = await r.json();
    currentChatId = ch.id;
  }

  inp.value = "";
  currentMessages.push({ role: "user", content: text, meta: "" });
  const wasWelcome = !document.getElementById("thread");
  if (wasWelcome) renderView();
  else appendMessageDOM("user", text, "");

  const asstDom = appendMessageDOM("assistant", "", "", true);
  isGenerating = true;
  setStatus("Generating...");

  let fullReply = "";
  let finalMeta = "";
  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: {"Content-Type":"application/json"},
      body: JSON.stringify({ chat_id: currentChatId, message: text })
    });
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split("\n\n");
      buf = lines.pop();
      for (const blk of lines) {
        if (!blk.startsWith("data: ")) continue;
        const ev = JSON.parse(blk.slice(6));
        if (ev.type === "ttft") {
          if (asstDom.metaSpan) asstDom.metaSpan.textContent = ev.info;
        } else if (ev.type === "adaptive") {
          setStatus(`Completing reply (>${ev.soft} tok)...`);
          if (asstDom.metaSpan) asstDom.metaSpan.textContent += " • adaptive extending...";
        } else if (ev.type === "token") {
          fullReply = ev.text;
          asstDom.bubble.innerHTML = renderMarkdown(fullReply);
          const area = document.getElementById("scrollArea");
          area.scrollTop = area.scrollHeight;
        } else if (ev.type === "done") {
          fullReply = ev.text;
          finalMeta = ev.meta;
          asstDom.bubble.innerHTML = renderMarkdown(fullReply);
          if (asstDom.metaSpan) asstDom.metaSpan.textContent = finalMeta;
        } else if (ev.type === "error") {
          asstDom.bubble.textContent = "Error: " + ev.error;
        }
      }
    }
    currentMessages.push({ role: "assistant", content: fullReply, meta: finalMeta });
    await loadChats();
  } finally {
    isGenerating = false;
    setStatus("Ready");
    const nextInp = document.getElementById("promptInput");
    if (nextInp) nextInp.focus();
  }
}

// Robust event listeners (no inline handler race with document click)
document.getElementById("modelTrigger").addEventListener("click", (e) => openPopover(e));
document.getElementById("modelPopover").addEventListener("click", (e) => e.stopPropagation());
document.addEventListener("click", () => closePopover());

function getSelectedModeArgs(bucketOverride) {
  const b = bucketOverride || currentBucket;
  const spec = document.getElementById("specToggle").checked && b === "s8";
  const maxTok = parseInt(document.getElementById("maxTokensSelect").value, 10);
  const adaptive = (maxTok === 0) ? true : document.getElementById("adaptiveToggle").checked;
  return [b, spec, maxTok, adaptive];
}

document.querySelectorAll(".opt-row").forEach(btn => {
  btn.addEventListener("click", () => {
    const b = btn.dataset.bucket;
    closePopover();
    applyModeRequest(...getSelectedModeArgs(b));
  });
});

document.getElementById("specToggle").addEventListener("change", () => {
  closePopover();
  applyModeRequest(...getSelectedModeArgs());
});

document.getElementById("adaptiveToggle").addEventListener("change", () => {
  closePopover();
  applyModeRequest(...getSelectedModeArgs());
});

document.getElementById("maxTokensSelect").addEventListener("change", () => {
  closePopover();
  applyModeRequest(...getSelectedModeArgs());
});

(async function init() {
  renderView();
  await fetchStatus();
  await loadChats();
  const cidParam = new URLSearchParams(window.location.search).get("chat");
  if (cidParam) await openChat(cidParam);
  const popParam = new URLSearchParams(window.location.search).get("menu");
  if (popParam === "1") openPopover();
})();
</script>
</body>
</html>
"""


def get_local_ips() -> List[str]:
    ips = []
    try:
        out = subprocess.check_output(["hostname", "-I"], text=True, timeout=2).strip()
        for x in out.split():
            if "." in x and not x.startswith("127."):
                ips.append(x)
    except Exception:
        pass
    if not ips:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ips.append(s.getsockname()[0])
            s.close()
        except Exception:
            ips.append("127.0.0.1")
    return ips


def get_free_ram_mb() -> int:
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) // 1024
    except Exception:
        pass
    return 0


def ensure_self_signed_cert(cert_dir: Path, ips: List[str]) -> Optional[ssl.SSLContext]:
    """Generate a self-signed TLS cert with SANs for all local IPs so HTTPS works on phones too."""
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_p = cert_dir / "cert.pem"
    key_p = cert_dir / "key.pem"
    san = ",".join([f"IP:{ip}" for ip in ips] + ["IP:127.0.0.1", "DNS:localhost"])
    if not (cert_p.exists() and key_p.exists()):
        try:
            subprocess.run(
                [
                    "openssl", "req", "-x509", "-newkey", "rsa:2048",
                    "-keyout", str(key_p), "-out", str(cert_p),
                    "-days", "3650", "-nodes",
                    "-subj", "/CN=rdk-x3-qwen",
                    "-addext", f"subjectAltName={san}",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            os.chmod(key_p, 0o600)
        except Exception:
            return None
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=str(cert_p), keyfile=str(key_p))
    return ctx


class DualProtoHTTPServer(ThreadingHTTPServer):
    """Serves both plain HTTP and HTTPS (via MSG_PEEK on byte 0x16) on the same port."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, RequestHandlerClass, ssl_ctx: Optional[ssl.SSLContext] = None):
        self.ssl_ctx = ssl_ctx
        super().__init__(server_address, RequestHandlerClass)

    def process_request_thread(self, request, client_address):
        try:
            if self.ssl_ctx is not None:
                request.settimeout(4.0)
                first = request.recv(1, socket.MSG_PEEK)
                request.settimeout(None)
                if first == b"\x16":
                    request = self.ssl_ctx.wrap_socket(request, server_side=True)
        except Exception:
            self.shutdown_request(request)
            return
        super().process_request_thread(request, client_address)


class ChatDatabase:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._lock = threading.Lock()
        with self._conn() as c:
            c.execute("PRAGMA journal_mode=WAL;")
            c.execute(
                """CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    bucket TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )"""
            )
            c.execute(
                """CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    meta TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    FOREIGN KEY(chat_id) REFERENCES chats(id) ON DELETE CASCADE
                )"""
            )

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(str(self.db_path), timeout=30)
        c.execute("PRAGMA foreign_keys=ON;")
        return c

    def list_chats(self) -> List[Dict]:
        with self._lock, self._conn() as c:
            rows = c.execute(
                "SELECT id, title, bucket, created_at, updated_at FROM chats ORDER BY updated_at DESC"
            ).fetchall()
            return [
                {"id": r[0], "title": r[1], "bucket": r[2], "created_at": r[3], "updated_at": r[4]}
                for r in rows
            ]

    def create_chat(self, bucket: str, title: str = "New Chat") -> Dict:
        cid = str(uuid.uuid4())[:8]
        now = time.time()
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO chats (id, title, bucket, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (cid, title, bucket, now, now),
            )
        return {"id": cid, "title": title, "bucket": bucket, "created_at": now, "updated_at": now, "messages": []}

    def get_chat(self, chat_id: str) -> Optional[Dict]:
        with self._lock, self._conn() as c:
            row = c.execute("SELECT id, title, bucket, created_at, updated_at FROM chats WHERE id = ?", (chat_id,)).fetchone()
            if not row:
                return None
            msgs = c.execute(
                "SELECT role, content, meta FROM messages WHERE chat_id = ? ORDER BY id ASC",
                (chat_id,),
            ).fetchall()
            return {
                "id": row[0],
                "title": row[1],
                "bucket": row[2],
                "created_at": row[3],
                "updated_at": row[4],
                "messages": [{"role": m[0], "content": m[1], "meta": m[2]} for m in msgs],
            }

    def delete_chat(self, chat_id: str):
        with self._lock, self._conn() as c:
            c.execute("DELETE FROM chats WHERE id = ?", (chat_id,))

    def add_message(self, chat_id: str, role: str, content: str, meta: str = "", new_title: Optional[str] = None, bucket: Optional[str] = None):
        now = time.time()
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO messages (chat_id, role, content, meta, created_at) VALUES (?, ?, ?, ?, ?)",
                (chat_id, role, content, meta, now),
            )
            if new_title is not None:
                c.execute("UPDATE chats SET title = ?, updated_at = ? WHERE id = ?", (new_title, now, chat_id))
            else:
                c.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))
            if bucket is not None:
                c.execute("UPDATE chats SET bucket = ? WHERE id = ?", (bucket, chat_id))


class EngineManager:
    def __init__(self, args):
        self.args = args
        self.tok, self.is_fast = load_tokenizer(args.tok_dir)
        self.bucket = args.bucket
        self.target_bucket = args.bucket
        self.spec_ngram = args.spec_ngram
        self.max_tokens = args.max_tokens
        self.adaptive = bool(getattr(args, "adaptive", True)) or (self.max_tokens == 0)
        self.loading = False
        self.loading_start_t = 0.0
        self.last_error = ""
        self.proc: Optional[subprocess.Popen] = None
        self.lock = threading.Lock()
        self.start_engine(self.bucket, self.spec_ngram, self.max_tokens, self.adaptive)

    @staticmethod
    def _effective_limits(max_tokens: int, adaptive: bool) -> Tuple[int, int]:
        if max_tokens <= 0:
            return 256, 1536
        if adaptive:
            return max_tokens, max(max_tokens, 1536)
        return max_tokens, max_tokens

    def _stop_proc(self):
        if self.proc is None:
            return
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()
        self.proc = None

    def start_engine(self, bucket: str, spec_ngram: bool, max_tokens: int, adaptive: Optional[bool] = None):
        if adaptive is None:
            adaptive = self.adaptive
        eff_adaptive = bool(adaptive) or (max_tokens == 0)
        soft_lim, hard_lim = self._effective_limits(max_tokens, eff_adaptive)
        self.loading = True
        self.target_bucket = bucket
        self.loading_start_t = time.time()
        self.last_error = ""
        try:
            self._stop_proc()
            cmd = [
                self.args.engine,
                "--mode", "repl",
                "--cpu-weights", self.args.cpu_weights,
                "--bin-dir", self.args.bin_dir,
                f"--{bucket}-only",
                "--n-gen", str(soft_lim),
                "--n-gen-hard", str(hard_lim),
                "--threads", str(self.args.threads),
            ]
            if eff_adaptive:
                cmd.append("--adaptive")
            if spec_ngram and bucket == "s8":
                cmd.append("--spec-ngram")
            mlp_p = Path("weights_rdk/qwen25_mlp_l02_03_05_q8row.bin")
            if bucket in ("s8", "s1") and mlp_p.exists():
                cmd.extend(["--cpu-mlps", str(mlp_p)])

            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
            while True:
                line = proc.stdout.readline()
                if not line:
                    err = proc.stderr.read()
                    raise RuntimeError(f"Engine failed to start: {err}")
                if line.strip() == "READY":
                    break
            self.proc = proc
            self.bucket = bucket
            self.spec_ngram = (spec_ngram and bucket == "s8")
            self.max_tokens = max_tokens
            self.adaptive = eff_adaptive
        except Exception as exc:
            self.last_error = str(exc)
            raise
        finally:
            self.loading = False

    def set_mode_live(self, max_tokens: int, adaptive: bool) -> bool:
        eff_adaptive = bool(adaptive) or (max_tokens == 0)
        soft_lim, hard_lim = self._effective_limits(max_tokens, eff_adaptive)
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    self.proc.stdin.write(f"NGEN {soft_lim} {hard_lim}\n")
                    self.proc.stdin.flush()
                    while True:
                        ln = self.proc.stdout.readline()
                        if not ln:
                            return False
                        if ln.strip().startswith("NGEN_OK "):
                            self.max_tokens = max_tokens
                            self.adaptive = eff_adaptive
                            return True
                except Exception:
                    return False
            self.max_tokens = max_tokens
            self.adaptive = eff_adaptive
            return True

    def switch_async(self, bucket: str, spec_ngram: bool, max_tokens: int, adaptive: bool):
        if self.loading:
            return False
        self.loading = True
        self.target_bucket = bucket
        self.loading_start_t = time.time()
        self.last_error = ""

        def _worker():
            with self.lock:
                try:
                    self.start_engine(bucket, spec_ngram, max_tokens, adaptive)
                except Exception as exc:
                    self.last_error = str(exc)
                    self.loading = False

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def encode_history(self, history: List[Tuple[str, Optional[str]]]) -> List[int]:
        prompt_str = format_chatml(history, self.args.system)
        enc = self.tok.encode(prompt_str)
        ids = enc.ids if self.is_fast else enc
        soft_lim, _ = self._effective_limits(self.max_tokens, self.adaptive)
        reserve = min(896, max(512, soft_lim)) if self.adaptive else soft_lim
        max_prompt = max(512, 2000 - reserve)
        while len(ids) > max_prompt and len(history) > 1:
            history.pop(0)
            prompt_str = format_chatml(history, self.args.system)
            enc = self.tok.encode(prompt_str)
            ids = enc.ids if self.is_fast else enc
        return ids

    def generate_stream(self, history: List[Tuple[str, Optional[str]]]):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self.start_engine(self.bucket, self.spec_ngram, self.max_tokens, self.adaptive)
            ids = self.encode_history(history)
            self.proc.stdin.write(",".join(str(x) for x in ids) + "\n")
            self.proc.stdin.flush()

            out_ids: List[int] = []
            ttft_info = ""
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError("Engine process terminated unexpectedly")
                line = line.strip()
                if line.startswith("TTFT "):
                    ttft_info = line
                    yield {"type": "ttft", "info": ttft_info}
                elif line.startswith("ADAPTIVE "):
                    parts = line.split()
                    soft_s = int(parts[1]) if len(parts) > 1 else self.max_tokens
                    hard_s = int(parts[2]) if len(parts) > 2 else 1536
                    yield {"type": "adaptive", "soft": soft_s, "hard": hard_s}
                elif line.startswith("TOK "):
                    tid = int(line[4:])
                    out_ids.append(tid)
                    txt = self.tok.decode(out_ids, skip_special_tokens=True)
                    yield {"type": "token", "text": txt}
                elif line.startswith("DONE "):
                    final_txt = self.tok.decode(out_ids, skip_special_tokens=True)
                    meta = f"{self.bucket.upper()} • {ttft_info} • {line}"
                    yield {"type": "done", "text": final_txt, "meta": meta}
                    break


def make_handler(db: ChatDatabase, mgr: EngineManager):
    class ChatHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send_json(self, code: int, obj):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> Dict:
            ln = int(self.headers.get("Content-Length", "0"))
            if ln < 0 or ln > 1_048_576:
                raise ValueError("Payload too large")
            raw = self.rfile.read(ln) if ln > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self):
            p = urlparse(self.path).path
            if p == "/":
                body = HTML_UI.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif p == "/api/status":
                elapsed = round(time.time() - mgr.loading_start_t, 1) if mgr.loading else 0.0
                self._send_json(200, {
                    "bucket": mgr.bucket,
                    "target_bucket": mgr.target_bucket,
                    "spec_ngram": mgr.spec_ngram,
                    "max_tokens": mgr.max_tokens,
                    "adaptive": mgr.adaptive,
                    "loading": mgr.loading,
                    "loading_elapsed_s": elapsed,
                    "last_error": mgr.last_error,
                    "free_ram_mb": get_free_ram_mb(),
                    "ips": get_local_ips(),
                })
            elif p == "/api/chats":
                self._send_json(200, db.list_chats())
            elif p.startswith("/api/chats/"):
                cid = p.split("/")[-1]
                ch = db.get_chat(cid)
                if not ch:
                    self._send_json(404, {"error": "Chat not found"})
                else:
                    self._send_json(200, ch)
            else:
                self._send_json(404, {"error": "Not found"})

        def do_DELETE(self):
            p = urlparse(self.path).path
            if p.startswith("/api/chats/"):
                cid = p.split("/")[-1]
                db.delete_chat(cid)
                self._send_json(200, {"ok": True})
            else:
                self._send_json(404, {"error": "Not found"})

        def do_POST(self):
            p = urlparse(self.path).path
            if p == "/api/chats":
                body = self._read_json()
                ch = db.create_chat(body.get("bucket", mgr.bucket))
                self._send_json(200, ch)
            elif p == "/api/mode":
                body = self._read_json()
                bucket = body.get("bucket", mgr.bucket)
                if bucket not in ("s1", "s8", "s64"):
                    self._send_json(400, {"error": "Invalid bucket"})
                    return
                spec = bool(body.get("spec_ngram", mgr.spec_ngram)) and (bucket == "s8")
                raw_max = int(body.get("max_tokens", mgr.max_tokens))
                max_tok = 0 if raw_max <= 0 else max(32, min(1536, raw_max))
                adaptive = True if max_tok == 0 else bool(body.get("adaptive", mgr.adaptive))
                if bucket == mgr.bucket and spec == mgr.spec_ngram and max_tok == mgr.max_tokens and adaptive == mgr.adaptive and not mgr.loading:
                    self._send_json(200, {"ok": True, "loading": False, "bucket": mgr.bucket, "max_tokens": mgr.max_tokens, "adaptive": mgr.adaptive})
                    return
                if bucket == mgr.bucket and spec == mgr.spec_ngram and not mgr.loading:
                    if mgr.set_mode_live(max_tok, adaptive):
                        self._send_json(200, {"ok": True, "loading": False, "bucket": mgr.bucket, "max_tokens": mgr.max_tokens, "adaptive": mgr.adaptive})
                        return
                started = mgr.switch_async(bucket, spec, max_tok, adaptive)
                if not started:
                    self._send_json(409, {"error": "Switch already in progress"})
                    return
                self._send_json(202, {"ok": True, "loading": True, "target_bucket": bucket})
            elif p == "/api/chat/stream":
                body = self._read_json()
                cid = body.get("chat_id")
                user_msg = (body.get("message") or "").strip()
                if not cid or not user_msg:
                    self._send_json(400, {"error": "Missing chat_id or message"})
                    return
                ch = db.get_chat(cid)
                if not ch:
                    self._send_json(404, {"error": "Chat not found"})
                    return

                pairs: List[Tuple[str, Optional[str]]] = []
                msgs = ch["messages"]
                i = 0
                while i < len(msgs):
                    if msgs[i]["role"] == "user":
                        u = msgs[i]["content"]
                        a = msgs[i + 1]["content"] if (i + 1 < len(msgs) and msgs[i + 1]["role"] == "assistant") else None
                        pairs.append((u, a))
                        i += 2 if a is not None else 1
                    else:
                        i += 1
                pairs.append((user_msg, None))

                new_title = user_msg[:42] + ("..." if len(user_msg) > 42 else "") if ch["title"] == "New Chat" else None
                db.add_message(cid, "user", user_msg, "", new_title=new_title, bucket=mgr.bucket)

                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                try:
                    final_text = ""
                    final_meta = ""
                    for ev in mgr.generate_stream(pairs):
                        payload = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(payload)
                        self.wfile.flush()
                        if ev["type"] == "done":
                            final_text = ev["text"]
                            final_meta = ev["meta"]
                    db.add_message(cid, "assistant", final_text, final_meta, bucket=mgr.bucket)
                except Exception as exc:
                    err_p = f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n".encode("utf-8")
                    self.wfile.write(err_p)
                    self.wfile.flush()
            else:
                self._send_json(404, {"error": "Not found"})

    return ChatHandler


def main():
    parser = argparse.ArgumentParser(description="RDK X3 BPU Offline Web Chat Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--engine", default="./build/qwen_rdk_engine")
    parser.add_argument("--cpu-weights", default="weights_rdk/qwen25_cpu_q8row.bin")
    parser.add_argument("--bin-dir", default="bin")
    parser.add_argument("--tok-dir", type=Path, default=Path("weights_rdk/tokenizer"))
    parser.add_argument("--bucket", default="s8", choices=["s1", "s8", "s64"])
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--no-adaptive", action="store_true", help="Disable adaptive extension past max-tokens")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--spec-ngram", action="store_true")
    parser.add_argument("--db-path", type=Path, default=Path("chats/history.db"))
    parser.add_argument("--system", default="You are Qwen, created by Alibaba Cloud. You are a helpful assistant.")
    args = parser.parse_args()
    args.adaptive = not args.no_adaptive

    ips = get_local_ips()
    ssl_ctx = ensure_self_signed_cert(args.db_path.parent, ips)
    db = ChatDatabase(args.db_path)
    mgr = EngineManager(args)
    print(f"\n=== RDK X3 BPU Web Chat Ready (bucket={mgr.bucket}, dual HTTP+HTTPS={'on' if ssl_ctx else 'off'}) ===")
    for ip in ips:
        print(f"  HTTP  : http://{ip}:{args.port}")
        if ssl_ctx:
            print(f"  HTTPS : https://{ip}:{args.port}")
    print(f"  History saved at: {args.db_path.resolve()}\n", flush=True)

    srv = DualProtoHTTPServer((args.host, args.port), make_handler(db, mgr), ssl_ctx=ssl_ctx)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        mgr._stop_proc()
        srv.server_close()


if __name__ == "__main__":
    main()
