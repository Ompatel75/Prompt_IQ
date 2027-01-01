export type ProviderName = 'openai' | 'gemini' | 'claude' | 'grok' | 'groq';

export interface UserResponse {
  id: number;
  email: string;
  username: string;
  is_active: boolean;
  created_at: string;
  last_login_at: string | null;
}

export interface TokenResponse {
  access_token: string;
  refresh_token: string;
  token_type: string;
  expires_in: number;
  user: UserResponse;
}

export interface MessageResponse {
  message: string;
}

export interface HealthResponse {
  status: string;
  model: string;
  device: string;
}

export interface CompressRequest {
  text: string;
  compression_ratio?: number;
}

export interface CompressResponse {
  compression_id?: number | null;
  original_text: string;
  compressed_text: string;
  original_tokens: number;
  compressed_tokens: number;
  compression_ratio: number;
  target_compression_ratio: number;
  reduction_percentage: number;
  processing_time_seconds: number;
}

export interface ChatMessageInput {
  role: 'user' | 'assistant';
  content: string;
}

export interface ProviderInfo {
  provider: ProviderName;
  display_name: string;
  default_model: string;
  env_var: string;
  key_prefix_hint: string;
  base_url: string;
}

export interface ChatRequest {
  prompt: string;
  conversation_id?: number;
  title?: string;
  compression_ratio?: number;
  api_key?: string;
  provider?: ProviderName;
  model?: string;
  system_prompt?: string;
  history?: ChatMessageInput[];
  base_url?: string;
  temperature?: number;
  max_tokens?: number;
  preserve_code?: boolean;
  preserve_urls?: boolean;
  protected_phrases?: string[];
}

export interface ChatResponse {
  compression_id?: number | null;
  conversation_id?: number | null;
  original_text: string;
  compressed_text: string;
  original_tokens: number;
  compressed_tokens: number;
  tokens_saved: number;
  compression_ratio: number;
  target_compression_ratio: number;
  reduction_percentage: number;
  processing_time_seconds: number;
  ai_called: boolean;
  provider: string | null;
  model: string | null;
  response_text: string | null;
  usage: Record<string, unknown> | null;
  message: string | null;
}

export interface AIGenerateRequest {
  prompt: string;
  conversation_id?: number;
  title?: string;
  provider?: ProviderName;
  model?: string;
  system_prompt?: string;
  history?: ChatMessageInput[];
  base_url?: string;
  api_key?: string;
  temperature?: number;
  max_tokens?: number;
}

export interface AIGenerateResponse {
  conversation_id?: number | null;
  provider: string;
  model: string;
  prompt_sent: string;
  response_text: string;
  usage: Record<string, unknown> | null;
}

export interface CompressAndGenerateRequest {
  text: string;
  conversation_id?: number;
  title?: string;
  compression_ratio?: number;
  provider?: ProviderName;
  model?: string;
  system_prompt?: string;
  history?: ChatMessageInput[];
  base_url?: string;
  api_key?: string;
  temperature?: number;
  max_tokens?: number;
  preserve_code?: boolean;
  preserve_urls?: boolean;
  protected_phrases?: string[];
}

export interface CompressAndGenerateResponse {
  compression_id?: number | null;
  conversation_id?: number | null;
  original_tokens: number;
  compressed_tokens: number;
  compression_ratio: number;
  reduction_percentage: number;
  compressed_text: string;
  provider: string;
  model: string;
  response_text: string;
  usage: Record<string, unknown> | null;
}

export interface ExtractedImageInfo {
  order: number;
  source: string;
  image_format: string | null;
  size_bytes: number;
  resolved: boolean;
  placeholder: string | null;
  data_base64: string | null;
}

export interface ExtractedCodeBlockInfo {
  order: number;
  source: string;
  language: string | null;
  content: string;
}

export interface FileCompressResponse {
  document_id?: number | null;
  filename: string;
  compressed_text: string;
  original_tokens: number;
  compressed_tokens: number;
  tokens_saved: number;
  reduction_pct: number;
  compress_rate: number;
  text_segments: number;
  untouched_code_segments: number;
  untouched_image_segments: number;
  untouched_table_segments: number;
  code_blocks: ExtractedCodeBlockInfo[];
  images: ExtractedImageInfo[];
}

export interface CompressionHistoryItem {
  id: number;
  user_id: number | null;
  original_text: string;
  compressed_text: string;
  original_tokens: number;
  compressed_tokens: number;
  tokens_saved: number;
  compression_ratio: number;
  target_compression_ratio: number;
  reduction_percentage: number;
  processing_time_seconds: number;
  source_endpoint: string;
  preservation_options: Record<string, unknown> | null;
  created_at: string;
}

export interface ChatMessageHistoryItem {
  id: number;
  conversation_id: number;
  role: 'user' | 'assistant';
  original_content: string;
  compressed_content: string | null;
  original_tokens: number | null;
  compressed_tokens: number | null;
  tokens_saved: number | null;
  compression_ratio: number | null;
  reduction_percentage: number | null;
  ai_called: boolean;
  provider: string | null;
  model: string | null;
  usage: Record<string, unknown> | null;
  created_at: string;
}

export interface ChatConversationSummary {
  id: number;
  user_id: number | null;
  title: string | null;
  provider: string | null;
  model: string | null;
  system_prompt: string | null;
  message_count: number;
  created_at: string;
  updated_at: string;
}

export interface ChatConversationDetail {
  id: number;
  user_id: number | null;
  title: string | null;
  provider: string | null;
  model: string | null;
  system_prompt: string | null;
  created_at: string;
  updated_at: string;
  messages: ChatMessageHistoryItem[];
}

export interface DeleteHistoryResponse {
  deleted: boolean;
  id: number;
}
