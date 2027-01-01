import { create } from 'zustand';
import {
  fetchCurrentUser,
  loginUser,
  logoutAllSessions,
  logoutUser,
  registerUser,
} from '../api/auth';
import {
  clearTokens,
  getAccessToken,
  getRefreshToken,
  setAuthFailureListener,
  setTokens,
} from '../api/client';
import type { UserResponse } from '../types/api';

interface AuthState {
  user: UserResponse | null;
  initialized: boolean;
  loading: boolean;
  initialize: () => Promise<void>;
  login: (email: string, password: string) => Promise<void>;
  register: (email: string, username: string, password: string) => Promise<void>;
  logout: () => Promise<void>;
  logoutAll: () => Promise<void>;
  forceClear: () => void;
}

export const useAuthStore = create<AuthState>((set) => {
  // Automatically clear auth state if Axios interceptor fails refresh.
  setAuthFailureListener(() => {
    set({ user: null, loading: false });
  });

  return {
    user: null,
    initialized: false,
    loading: false,

    initialize: async () => {
      const access = getAccessToken();
      const refresh = getRefreshToken();
      if (!access && !refresh) {
        set({ user: null, initialized: true });
        return;
      }
      set({ loading: true });
      try {
        const user = await fetchCurrentUser();
        set({ user, initialized: true, loading: false });
      } catch {
        clearTokens();
        set({ user: null, initialized: true, loading: false });
      }
    },

    login: async (email, password) => {
      set({ loading: true });
      try {
        const data = await loginUser({ email, password });
        setTokens(data.access_token, data.refresh_token);
        set({ user: data.user, loading: false, initialized: true });
      } catch (err) {
        set({ loading: false });
        throw err;
      }
    },

    register: async (email, username, password) => {
      set({ loading: true });
      try {
        const data = await registerUser({ email, username, password });
        setTokens(data.access_token, data.refresh_token);
        set({ user: data.user, loading: false, initialized: true });
      } catch (err) {
        set({ loading: false });
        throw err;
      }
    },

    logout: async () => {
      try {
        if (getAccessToken()) {
          await logoutUser();
        }
      } catch {
        // Proceed with local token cleanup even if server revocation fails.
      } finally {
        clearTokens();
        set({ user: null });
      }
    },

    logoutAll: async () => {
      try {
        await logoutAllSessions();
      } finally {
        clearTokens();
        set({ user: null });
      }
    },

    forceClear: () => {
      clearTokens();
      set({ user: null });
    },
  };
});
