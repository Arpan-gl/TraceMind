export interface Conversation {
  id: string;
  title: string;
  updated_at?: string | null;
}

export interface MessageMeta {
  route?: string;
  studied_topic?: string;
  sources_used?: string[];
  trajectory_id?: string;
  evidence_channels?: Record<string, number>;
  feedback?: number;
}

export interface Message {
  id: string;
  conversation_id: string;
  role: "user" | "assistant" | "system";
  content: string;
  token_count: number;
  created_at: string;
  meta?: MessageMeta;
}

export interface AuthResponse {
  access_token: string;
  token_type: string;
}

export interface KnowledgeDocument {
  document_id: string;
  filename: string;
  characters?: number;
  chunks_indexed?: number;
}

export interface StudiedTopic {
  node_id: string;
  topic: string;
  summary: string;
  source_type: string;
  conversation_id: string;
  updated_at: string;
}

export interface V2QueryResponse {
  route: string;
  answer?: string | null;
  question?: string | null;
  report_id?: string | null;
  report_title?: string | null;
  executive_summary?: string | null;
  key_findings: string[];
  markdown?: string | null;
  sources_found: number;
  chunks_indexed: number;
  revision_rounds: number;
  generated_at: string;
  trajectory_id: string;
  studied_topic: string;
  sources_used: string[];
  evidence_channels: Record<string, number>;
  sufficiency_confidence: number;
  karl_steps: number;
  oapl_advantage: number;
}
