import axios from "axios";
import { clearToken, getToken } from "./auth";
import type {
  AuthResponse,
  Conversation,
  KnowledgeDocument,
  Message,
  StudiedTopic,
  V2QueryResponse,
} from "./types";

export const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000",
});

function throwApiError(error: unknown): never {
  if (axios.isAxiosError(error)) {
    const detail = error.response?.data?.detail;
    throw new Error(typeof detail === "string" ? detail : error.message);
  }
  throw error instanceof Error ? error : new Error("Request failed");
}

api.interceptors.request.use((config) => {
  const token = getToken();
  if (token) {
    config.headers = config.headers ?? {};
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

export async function register(email: string, password: string): Promise<AuthResponse> {
  try {
    const { data } = await api.post<AuthResponse>("/auth/register", { email, password });
    return data;
  } catch (error) {
    throwApiError(error);
  }
}

export async function login(email: string, password: string): Promise<AuthResponse> {
  try {
    const { data } = await api.post<AuthResponse>("/auth/login", { email, password });
    return data;
  } catch (error) {
    throwApiError(error);
  }
}

export async function listConversations(): Promise<Conversation[]> {
  const { data } = await api.get<Conversation[]>("/conversations");
  return data;
}

export async function createConversation(title: string): Promise<Conversation> {
  const { data } = await api.post<Conversation>("/conversations", { title });
  return data;
}

export async function deleteConversation(conversationId: string): Promise<void> {
  await api.delete(`/conversations/${conversationId}`);
}

export async function getConversationMessages(conversationId: string): Promise<Message[]> {
  const { data } = await api.get<Message[]>(`/conversations/${conversationId}/messages`);
  return data;
}

export function signOut(): void {
  clearToken();
}

export async function listKnowledgeDocuments(): Promise<KnowledgeDocument[]> {
  const { data } = await api.get<KnowledgeDocument[]>("/v2/documents");
  return data;
}

export async function uploadKnowledgeDocument(file: File): Promise<KnowledgeDocument> {
  const form = new FormData();
  form.append("file", file);
  const { data } = await api.post<KnowledgeDocument>("/v2/documents", form);
  return data;
}

export interface VoiceResponse {
  transcript: string;
  response_text: string;
  audio_base64: string | null;
  audio_format: string | null;
}

export async function submitVoiceRecording(blob: Blob, history: Message[]): Promise<VoiceResponse> {
  const form = new FormData();
  form.append("audio", blob, "voice.webm");
  form.append("history_json", JSON.stringify(history.map(({ role, content }) => ({ role, content }))));
  const { data } = await api.post<VoiceResponse>("/v2/voice", form);
  return data;
}

export async function queryStudyGraph(
  query: string,
  history: Message[],
  conversationId?: string,
): Promise<V2QueryResponse> {
  try {
    const { data } = await api.post<V2QueryResponse>("/v2/query", {
      query,
      history: history.slice(-6).map(({ role, content }) => ({ role, content })),
      conversation_id: conversationId ?? null,
      persist_messages: Boolean(conversationId),
    });
    return data;
  } catch (error) {
    throwApiError(error);
  }
}

export async function listStudiedTopics(): Promise<StudiedTopic[]> {
  const { data } = await api.get<StudiedTopic[]>("/v2/graph/topics");
  return data;
}

export async function submitTrajectoryFeedback(
  trajectoryId: string,
  feedback: -1 | 0 | 1,
): Promise<void> {
  await api.post("/v2/feedback", { trajectory_id: trajectoryId, feedback });
}
