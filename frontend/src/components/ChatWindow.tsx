import { useEffect, useMemo, useState, useRef, type FormEvent } from "react";
import { Copy, Check, Send, Paperclip, Sparkles, StopCircle, Mic, Square } from "lucide-react";

import { Button } from "./ui/button";
import { Badge } from "./ui/badge";
import { ScrollArea } from "./ui/scroll-area";
import { Separator } from "./ui/separator";
import { Skeleton } from "./ui/skeleton";
import { streamChatResponse } from "../lib/stream";
import { listKnowledgeDocuments, submitVoiceRecording, uploadKnowledgeDocument } from "../lib/api";
import type { KnowledgeDocument } from "../lib/types";
import type { Message } from "../lib/types";
import { formatRelativeTime } from "../lib/time";
import { useAppContext } from "../state/app-context";

const SUGGESTIONS = [
  { title: "Explain Concepts", prompt: "Explain quantum computing in simple terms for a beginner." },
  { title: "Write Code", prompt: "Write a React hook to manage localStorage state dynamically." },
  { title: "Draft Message", prompt: "Draft a polite email asking for an extension on a deadline." },
  { title: "Brainstorm Ideas", prompt: "Give me 5 creative ideas for a marketing campaign of a new SaaS." }
];

export function ChatWindow() {
  const { activeConversationId, messages, loadingMessages, startConversation } = useAppContext();
  const [draft, setDraft] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamText, setStreamText] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [controller, setController] = useState<AbortController | null>(null);
  const [displayMessages, setDisplayMessages] = useState<Message[]>(messages);
  const [documents, setDocuments] = useState<KnowledgeDocument[]>([]);
  const [uploading, setUploading] = useState(false);
  const [recording, setRecording] = useState(false);

  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const voiceChunksRef = useRef<Blob[]>([]);

  useEffect(() => {
    void listKnowledgeDocuments().then(setDocuments).catch(() => undefined);
  }, []);

  async function handleDocumentUpload(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    setUploading(true);
    setError(null);
    try {
      const document = await uploadKnowledgeDocument(file);
      setDocuments((current) => [document, ...current.filter((item) => item.document_id !== document.document_id)]);
    } catch (uploadError) {
      setError(uploadError instanceof Error ? uploadError.message : "Document upload failed");
    } finally {
      setUploading(false);
    }
  }

  async function toggleVoiceRecording() {
    if (recording) {
      mediaRecorderRef.current?.stop();
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      setError("Voice recording is not supported by this browser");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      voiceChunksRef.current = [];
      mediaStreamRef.current = stream;
      mediaRecorderRef.current = recorder;
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) voiceChunksRef.current.push(event.data);
      };
      recorder.onstop = () => {
        const blob = new Blob(voiceChunksRef.current, { type: recorder.mimeType || "audio/webm" });
        stream.getTracks().forEach((track) => track.stop());
        mediaStreamRef.current = null;
        mediaRecorderRef.current = null;
        setRecording(false);
        setUploading(true);
        void submitVoiceRecording(blob, displayMessages)
          .then((response) => {
            const createdAt = new Date().toISOString();
            setDisplayMessages((current) => [
              ...current,
              ...(response.transcript ? [{ id: crypto.randomUUID(), conversation_id: activeConversationId ?? "", role: "user" as const, content: response.transcript, token_count: 0, created_at: createdAt }] : []),
              ...(response.response_text ? [{ id: crypto.randomUUID(), conversation_id: activeConversationId ?? "", role: "assistant" as const, content: response.response_text, token_count: 0, created_at: createdAt }] : []),
            ]);
            if (response.audio_base64) {
              const audio = new Audio(`data:audio/${response.audio_format ?? "mpeg"};base64,${response.audio_base64}`);
              void audio.play();
            }
          })
          .catch((voiceError) => setError(voiceError instanceof Error ? voiceError.message : "Voice request failed"))
          .finally(() => setUploading(false));
      };
      recorder.start();
      setRecording(true);
      setError(null);
    } catch (voiceError) {
      setError(voiceError instanceof Error ? voiceError.message : "Microphone permission was denied");
    }
  }

  useEffect(() => {
    setDisplayMessages(messages);
  }, [messages]);

  // Auto-scroll to bottom on message change or streaming text
  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [displayMessages, streamText, isStreaming]);

  // Auto-resize textarea
  useEffect(() => {
    const textarea = textareaRef.current;
    if (!textarea) return;
    textarea.style.height = "auto";
    textarea.style.height = `${Math.min(textarea.scrollHeight, 180)}px`;
  }, [draft]);

  async function sendMessage(text: string) {
    if (!text.trim() || isStreaming) {
      return;
    }

    let conversationId = activeConversationId;
    if (!conversationId) {
      try {
        const conversation = await startConversation();
        conversationId = conversation.id;
      } catch (conversationError) {
        setError(conversationError instanceof Error ? conversationError.message : "Could not start a new chat");
        return;
      }
    }

    const userMessage: Message = {
      id: crypto.randomUUID(),
      conversation_id: conversationId,
      role: "user",
      content: text,
      token_count: Math.max(1, Math.ceil(text.length / 4)),
      created_at: new Date().toISOString(),
    };

    setDisplayMessages((current) => [...current, userMessage]);
    setDraft("");
    setError(null);
    setIsStreaming(true);
    setStreamText("");

    const abortController = new AbortController();
    setController(abortController);
    let assistantText = "";

    try {
      await streamChatResponse(
        `${import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000"}/chat/${conversationId}/stream`,
        {
          message: userMessage.content,
          provider: "openrouter",
          model: "google/gemini-2.5-flash-lite",
          session_id: crypto.randomUUID(),
        },
        (chunk) => {
          assistantText += chunk;
          setStreamText((current) => current + chunk);
        },
        abortController.signal,
      );
      setDisplayMessages((current) => [
        ...current,
        {
          id: crypto.randomUUID(),
          conversation_id: conversationId,
          role: "assistant" as const,
          content: assistantText,
          token_count: Math.max(1, Math.ceil(assistantText.length / 4)),
          created_at: new Date().toISOString(),
        },
      ]);
    } catch (sendError) {
      if (!(sendError instanceof DOMException && sendError.name === "AbortError")) {
        setError(sendError instanceof Error ? sendError.message : "Chat stream failed");
      }
    } finally {
      setIsStreaming(false);
      setController(null);
      setStreamText("");
    }
  }

  function stopStream() {
    controller?.abort();
    setController(null);
    setIsStreaming(false);
  }

  function handleKeyDown(event: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void sendMessage(draft);
    }
  }

  const visibleMessages = useMemo(
    () => (isStreaming && streamText ? [...displayMessages, { id: "streaming", conversation_id: activeConversationId ?? "", role: "assistant" as const, content: streamText, token_count: 0, created_at: new Date().toISOString() }] : displayMessages),
    [activeConversationId, displayMessages, isStreaming, streamText],
  );

  const MessageBubble = ({ message }: { message: Message }) => {
    const [copied, setCopied] = useState(false);
    const isUser = message.role === "user";

    const copyToClipboard = async () => {
      try {
        await navigator.clipboard.writeText(message.content);
        setCopied(true);
        setTimeout(() => setCopied(false), 2000);
      } catch (err) {
        console.error("Failed to copy text: ", err);
      }
    };

    return (
      <div className={`flex flex-col ${isUser ? "items-end" : "items-start"} mb-6 animate-fade-in`}>
        <div
          className={`group relative max-w-[80%] rounded-2xl px-4 py-3 text-sm shadow-sm transition-all leading-relaxed ${
            isUser
              ? "bg-brand text-white rounded-br-none"
              : "bg-surface-100 text-surface-800 rounded-bl-none border border-surface-200"
          }`}
        >
          <p className="whitespace-pre-wrap">{message.content}</p>
          
          {!isUser && message.content && (
            <button
              onClick={copyToClipboard}
              className="absolute top-2 right-2 p-1 rounded-lg bg-white/90 border border-surface-200 text-surface-500 hover:text-surface-800 opacity-0 group-hover:opacity-100 transition-opacity shadow-sm"
              title="Copy message"
            >
              {copied ? <Check className="h-3.5 w-3.5 text-green-600" /> : <Copy className="h-3.5 w-3.5" />}
            </button>
          )}
        </div>
        <span className="text-[10px] text-surface-400 mt-1 px-1">
          {formatRelativeTime(message.created_at)}
        </span>
      </div>
    );
  };

  return (
    <section className="flex h-full flex-1 flex-col bg-white text-surface-900">
      {/* Active Conversation Title Header */}
      <div className="border-b border-surface-200 bg-white px-6 py-4 shadow-sm z-10">
        <div className="flex items-center justify-between gap-4">
          <div>
            <h2 className="text-sm font-bold text-surface-900 flex items-center gap-2">
              <span className="h-2 w-2 rounded-full bg-brand animate-pulse" />
              AI Assistant Session
            </h2>
            <p className="text-xs text-surface-400">Gemini 2.5 Flash Lite via OpenRouter · Groq Whisper for voice</p>
          </div>
          <div className="flex items-center gap-2">
            {isStreaming ? (
              <Badge variant="success" className="animate-pulse font-semibold px-2 py-0.5">
                Streaming
              </Badge>
            ) : null}
            {isStreaming ? (
              <Button type="button" variant="outline" size="sm" onClick={stopStream} className="h-8">
                Stop
              </Button>
            ) : null}
          </div>
        </div>
      </div>

      {/* Message List area */}
      <div className="flex-1 overflow-hidden relative">
        <ScrollArea className="h-full px-6 py-6">
          <div className="max-w-3xl mx-auto h-full flex flex-col justify-between">
            {loadingMessages ? (
              <div className="space-y-6">
                <div className="flex flex-col items-start gap-2">
                  <Skeleton className="h-14 w-2/3" />
                  <Skeleton className="h-3 w-20" />
                </div>
                <div className="flex flex-col items-end gap-2">
                  <Skeleton className="h-14 w-1/2" />
                  <Skeleton className="h-3 w-20" />
                </div>
                <div className="flex flex-col items-start gap-2">
                  <Skeleton className="h-14 w-3/4" />
                  <Skeleton className="h-3 w-20" />
                </div>
              </div>
            ) : visibleMessages.length === 0 ? (
              /* Empty Landing State */
              <div className="flex flex-1 flex-col items-center justify-center p-6 text-center max-w-2xl mx-auto h-full animate-fade-in my-auto">
                <div className="mb-6 flex h-16 w-16 items-center justify-center rounded-2xl bg-brand/10 text-brand shadow-md shadow-brand/5">
                  <svg width="36" height="36" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <path d="M12 2L22 12L12 22L2 12L12 2Z" stroke="currentColor" strokeWidth="2.5" strokeLinejoin="round"/>
                    <path d="M12 6L18 12L12 18L6 12L12 6Z" fill="currentColor"/>
                  </svg>
                </div>
                <h2 className="text-2xl font-bold tracking-tight text-surface-900">Welcome to TraceMind</h2>
                <p className="mt-2 text-sm text-surface-500 max-w-md leading-relaxed">
                  Built to think. Designed to assist. Experience instant reasoning and high-fidelity streaming responses.
                </p>
                
                <div className="mt-10 w-full space-y-3">
                  <p className="text-xs font-semibold text-surface-400 uppercase tracking-wider text-left pl-1">Suggested Prompts</p>
                  <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                    {SUGGESTIONS.map((suggestion, idx) => (
                      <button
                        key={idx}
                        onClick={() => void sendMessage(suggestion.prompt)}
                        className="flex flex-col items-start rounded-xl border border-surface-200 bg-white p-3 text-left transition duration-200 hover:border-brand hover:bg-brand-50/20 hover:shadow-sm"
                      >
                        <span className="text-xs font-bold text-surface-800">{suggestion.title}</span>
                        <span className="text-[11px] text-surface-400 mt-0.5 line-clamp-1">{suggestion.prompt}</span>
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            ) : (
              /* Message Bubbles Container */
              <div className="flex-1">
                {visibleMessages.map((message) => (
                  <MessageBubble key={message.id} message={message} />
                ))}
                {isStreaming && !streamText && (
                  <div className="flex flex-col items-start mb-6 animate-fade-in">
                    <div className="flex items-center gap-2 text-xs text-surface-500 bg-surface-100 border border-surface-200 px-4 py-3 rounded-2xl rounded-bl-none max-w-xs animate-pulse-subtle">
                      <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-brand" />
                      <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-brand [animation-delay:150ms]" />
                      <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-brand [animation-delay:300ms]" />
                      <span>Thinking...</span>
                    </div>
                  </div>
                )}
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>
        </ScrollArea>
      </div>

      {/* Floating Circular Input Box */}
      <div className="p-4 border-t border-surface-100 bg-white z-10">
        <div className="max-w-3xl mx-auto">
          <form
            onSubmit={(e) => { e.preventDefault(); void sendMessage(draft); }}
            className="relative flex flex-col rounded-2xl border border-surface-200 bg-white shadow-sm focus-within:border-brand focus-within:ring-2 focus-within:ring-brand/10 transition-all overflow-hidden"
          >
            <textarea
              ref={textareaRef}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Type a message or press Enter to send..."
              rows={1}
              className="w-full resize-none border-0 bg-transparent px-4 py-3 text-sm text-surface-900 placeholder:text-surface-400 focus:outline-none focus:ring-0 min-h-[44px] max-h-[180px] leading-relaxed"
            />
            <div className="flex items-center justify-between border-t border-surface-50 px-3 py-2 bg-surface-50/50">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="p-1.5 rounded-lg text-surface-400 hover:text-surface-600 hover:bg-surface-100 transition-colors"
                  title="Attach file"
                >
                  <Paperclip className="h-4 w-4" />
                </button>
                <input ref={fileInputRef} type="file" accept=".txt,.md,.markdown,.csv,.json,.pdf,.docx" className="hidden" onChange={handleDocumentUpload} />
                <button
                  type="button"
                  onClick={() => void toggleVoiceRecording()}
                  className={`p-1.5 rounded-lg transition-colors ${recording ? "text-red-600 bg-red-50" : "text-surface-400 hover:text-surface-600 hover:bg-surface-100"}`}
                  title={recording ? "Stop recording" : "Record voice query"}
                  aria-label={recording ? "Stop recording" : "Record voice query"}
                >
                  {recording ? <Square className="h-4 w-4" /> : <Mic className="h-4 w-4" />}
                </button>
                {uploading ? <span className="text-[10px] text-brand">Indexing…</span> : null}
                <div className="flex items-center gap-1 px-2 py-0.5 rounded-md bg-brand-50 border border-brand-100 text-[10px] text-brand font-medium">
                  <Sparkles className="h-3 w-3" />
                  <span>OpenRouter + Groq Whisper</span>
                </div>
              </div>
              <div className="flex items-center gap-2">
                {isStreaming ? (
                  <Button
                    type="button"
                    variant="danger"
                    size="sm"
                    onClick={stopStream}
                    className="flex items-center gap-1.5 py-1 px-3 text-xs"
                  >
                    <StopCircle className="h-3.5 w-3.5" />
                    Stop
                  </Button>
                ) : (
                  <Button
                    type="submit"
                    disabled={!draft.trim()}
                    size="icon"
                    className="h-8 w-8 rounded-full"
                  >
                    <Send className="h-3.5 w-3.5" />
                  </Button>
                )}
              </div>
            </div>
          </form>
          {error ? (
            <p className="mt-2 text-xs text-red-600 border-l-2 border-red-500 pl-2 py-0.5 bg-red-50 rounded-r-md">
              {error}
            </p>
          ) : null}
          <p className="text-[10px] text-center text-surface-400 mt-2">
            TraceMind can make mistakes. Verify important information.
          </p>
          {documents.length > 0 ? (
            <div className="mt-2 flex flex-wrap justify-center gap-1.5" aria-label="Indexed documents">
              {documents.map((document) => <span key={document.document_id} className="rounded-full bg-brand-50 px-2 py-0.5 text-[10px] text-brand">{document.filename}</span>)}
            </div>
          ) : null}
        </div>
      </div>
    </section>
  );
}
