import { create } from 'zustand';

export interface LocalChatBubble {
  id: string;
  role: 'user' | 'assistant' | 'notice';
  content: string;
  compressedContent?: string | null;
  originalTokens?: number | null;
  compressedTokens?: number | null;
  tokensSaved?: number | null;
  reductionPct?: number | null;
  provider?: string | null;
  model?: string | null;
  usage?: Record<string, unknown> | null;
  attachedFiles?: string[];
}

interface ChatState {
  activeConversationId: number | null;
  bubbles: LocalChatBubble[];
  setActiveConversation: (id: number | null, bubbles?: LocalChatBubble[]) => void;
  appendBubbles: (...items: LocalChatBubble[]) => void;
  resetConversation: () => void;
}

export const useChatStore = create<ChatState>((set) => ({
  activeConversationId: null,
  bubbles: [],
  setActiveConversation: (id, bubbles) =>
    set((state) => ({
      activeConversationId: id,
      bubbles: bubbles ?? state.bubbles,
    })),
  appendBubbles: (...items) =>
    set((state) => ({
      bubbles: [...state.bubbles, ...items],
    })),
  resetConversation: () => set({ activeConversationId: null, bubbles: [] }),
}));
