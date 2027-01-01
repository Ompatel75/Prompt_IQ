import { apiClient, getRefreshToken } from './client';
import type { MessageResponse, TokenResponse, UserResponse } from '../types/api';

export async function registerUser(payload: {
  email: string;
  username: string;
  password: string;
}): Promise<TokenResponse> {
  const { data } = await apiClient.post<TokenResponse>('/auth/register', payload);
  return data;
}

export async function loginUser(payload: {
  email: string;
  password: string;
}): Promise<TokenResponse> {
  const { data } = await apiClient.post<TokenResponse>('/auth/login', payload);
  return data;
}

export async function refreshSession(refreshToken: string): Promise<TokenResponse> {
  const { data } = await apiClient.post<TokenResponse>('/auth/refresh', {
    refresh_token: refreshToken,
  });
  return data;
}

export async function fetchCurrentUser(): Promise<UserResponse> {
  const { data } = await apiClient.get<UserResponse>('/auth/me');
  return data;
}

export async function logoutUser(): Promise<MessageResponse> {
  const refresh_token = getRefreshToken() ?? undefined;
  const { data } = await apiClient.post<MessageResponse>('/auth/logout', {
    refresh_token,
  });
  return data;
}

export async function logoutAllSessions(): Promise<MessageResponse> {
  const { data } = await apiClient.post<MessageResponse>('/auth/logout-all');
  return data;
}

export async function changePassword(payload: {
  current_password: string;
  new_password: string;
}): Promise<MessageResponse> {
  const { data } = await apiClient.post<MessageResponse>('/auth/change-password', payload);
  return data;
}
