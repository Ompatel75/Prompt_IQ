import { apiClient } from './client';
import type { FileCompressResponse } from '../types/api';

export async function compressFile(
  file: File,
  compressRate: number = 0.5,
): Promise<FileCompressResponse> {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('compress_rate', String(compressRate));

  const { data } = await apiClient.post<FileCompressResponse>('/files/compress', formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
  });
  return data;
}
