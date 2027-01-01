import { apiClient } from './client';
import type {
  ChatConversationDetail,
  ChatConversationSummary,
  CompressionHistoryItem,
  DeleteHistoryResponse,
} from '../types/api';

export async function listCompressions(
  limit: number = 20,
  offset: number = 0,
): Promise<CompressionHistoryItem[]> {
  const { data } = await apiClient.get<CompressionHistoryItem[]>('/history/compressions', {
    params: { limit, offset },
  });
  return data;
}

export async function getCompression(id: number): Promise<CompressionHistoryItem> {
  const { data } = await apiClient.get<CompressionHistoryItem>(`/history/compressions/${id}`);
  return data;
}

export async function deleteCompression(id: number): Promise<DeleteHistoryResponse> {
  const { data } = await apiClient.delete<DeleteHistoryResponse>(`/history/compressions/${id}`);
  return data;
}

export async function listChats(
  limit: number = 20,
  offset: number = 0,
): Promise<ChatConversationSummary[]> {
  const { data } = await apiClient.get<ChatConversationSummary[]>('/history/chats', {
    params: { limit, offset },
  });
  return data;
}

export async function getChat(id: number): Promise<ChatConversationDetail> {
  const { data } = await apiClient.get<ChatConversationDetail>(`/history/chats/${id}`);
  return data;
}

export async function deleteChat(id: number): Promise<DeleteHistoryResponse> {
  const { data } = await apiClient.delete<DeleteHistoryResponse>(`/history/chats/${id}`);
  return data;
}
