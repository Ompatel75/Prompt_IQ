import { apiClient } from './client';
import type {
  AIGenerateRequest,
  AIGenerateResponse,
  ChatRequest,
  ChatResponse,
  CompressAndGenerateRequest,
  CompressAndGenerateResponse,
  ProviderInfo,
} from '../types/api';

export async function listProviders(): Promise<ProviderInfo[]> {
  const { data } = await apiClient.get<ProviderInfo[]>('/ai/providers');
  return data;
}

export async function sendChat(payload: ChatRequest): Promise<ChatResponse> {
  const { data } = await apiClient.post<ChatResponse>('/ai/chat', payload);
  return data;
}

export async function generateRaw(payload: AIGenerateRequest): Promise<AIGenerateResponse> {
  const { data } = await apiClient.post<AIGenerateResponse>('/ai/generate', payload);
  return data;
}

export async function compressAndGenerate(
  payload: CompressAndGenerateRequest,
): Promise<CompressAndGenerateResponse> {
  const { data } = await apiClient.post<CompressAndGenerateResponse>(
    '/ai/compress-and-generate',
    payload,
  );
  return data;
}
