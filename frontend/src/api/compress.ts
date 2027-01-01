import { apiClient } from './client';
import type { CompressRequest, CompressResponse, HealthResponse } from '../types/api';

export async function compressPrompt(payload: CompressRequest): Promise<CompressResponse> {
  const { data } = await apiClient.post<CompressResponse>('/compress', payload);
  return data;
}

export async function checkHealth(): Promise<HealthResponse> {
  const { data } = await apiClient.get<HealthResponse>('/health');
  return data;
}
