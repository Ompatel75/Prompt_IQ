import { useCallback, useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { extractApiError } from '../api/client';
import {
  deleteChat,
  deleteCompression,
  getChat,
  listChats,
  listCompressions,
} from '../api/history';
import { Button } from '../components/Button';
import { CheckIcon, CopyIcon, TrashIcon } from '../components/Icons';
import { StatsRow } from '../components/StatsRow';
import { useChatStore, type LocalChatBubble } from '../store/chatStore';
import { toast } from '../store/toastStore';
import type {
  ChatConversationDetail,
  ChatConversationSummary,
  CompressionHistoryItem,
} from '../types/api';

type Tab = 'shortened' | 'chats';
const PAGE_SIZE = 10;

function formatDate(iso: string): string {
  try {
    return new Date(iso).toLocaleString();
  } catch {
    return iso;
  }
}

export function HistoryPage() {
  const navigate = useNavigate();
  const setActiveConversation = useChatStore((s) => s.setActiveConversation);

  const [tab, setTab] = useState<Tab>('shortened');
  const [compOffset, setCompOffset] = useState(0);
  const [chatOffset, setChatOffset] = useState(0);

  const [compressions, setCompressions] = useState<CompressionHistoryItem[]>([]);
  const [chats, setChats] = useState<ChatConversationSummary[]>([]);
  const [loading, setLoading] = useState(false);

  const [expandedCompId, setExpandedCompId] = useState<number | null>(null);
  const [expandedChatId, setExpandedChatId] = useState<number | null>(null);
  const [chatDetails, setChatDetails] = useState<Record<number, ChatConversationDetail>>({});
  const [loadingChatId, setLoadingChatId] = useState<number | null>(null);

  const [confirmDeleteComp, setConfirmDeleteComp] = useState<number | null>(null);
  const [confirmDeleteChat, setConfirmDeleteChat] = useState<number | null>(null);
  const [copiedId, setCopiedId] = useState<number | null>(null);

  const loadCompressions = useCallback(async (offset: number) => {
    setLoading(true);
    try {
      const items = await listCompressions(PAGE_SIZE, offset);
      setCompressions(items);
    } catch (err) {
      toast.error(extractApiError(err));
    } finally {
      setLoading(false);
    }
  }, []);

  const loadChats = useCallback(async (offset: number) => {
    setLoading(true);
    try {
      const items = await listChats(PAGE_SIZE, offset);
      setChats(items);
    } catch (err) {
      toast.error(extractApiError(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (tab === 'shortened') {
      loadCompressions(compOffset);
    } else {
      loadChats(chatOffset);
    }
  }, [tab, compOffset, chatOffset, loadCompressions, loadChats]);

  const handleToggleChat = async (id: number) => {
    if (expandedChatId === id) {
      setExpandedChatId(null);
      return;
    }
    setExpandedChatId(id);
    if (!chatDetails[id]) {
      setLoadingChatId(id);
      try {
        const detail = await getChat(id);
        setChatDetails((prev) => ({ ...prev, [id]: detail }));
      } catch (err) {
        toast.error(extractApiError(err));
      } finally {
        setLoadingChatId(null);
      }
    }
  };

  const handleDeleteComp = async (id: number) => {
    try {
      await deleteCompression(id);
      setConfirmDeleteComp(null);
      if (expandedCompId === id) setExpandedCompId(null);
      toast.success('Item deleted.');
      loadCompressions(compOffset);
    } catch (err) {
      toast.error(extractApiError(err));
    }
  };

  const handleDeleteChat = async (id: number) => {
    try {
      await deleteChat(id);
      setConfirmDeleteChat(null);
      if (expandedChatId === id) setExpandedChatId(null);
      setChatDetails((prev) => {
        const next = { ...prev };
        delete next[id];
        return next;
      });
      toast.success('Chat deleted.');
      loadChats(chatOffset);
    } catch (err) {
      toast.error(extractApiError(err));
    }
  };

  const handleContinueInChat = (detail: ChatConversationDetail) => {
    const bubbles: LocalChatBubble[] = detail.messages.map((m) => ({
      id: `hist-${m.id}`,
      role: m.role,
      content: m.original_content,
      compressedContent: m.compressed_content,
      originalTokens: m.original_tokens,
      compressedTokens: m.compressed_tokens,
      tokensSaved: m.tokens_saved,
      reductionPct: m.reduction_percentage,
      provider: m.provider,
      model: m.model,
      usage: m.usage,
    }));
    setActiveConversation(detail.id, bubbles);
    navigate('/app/chat');
  };

  const handleCopyComp = async (item: CompressionHistoryItem) => {
    await navigator.clipboard.writeText(item.compressed_text);
    setCopiedId(item.id);
    toast.success('Copied to clipboard.');
    window.setTimeout(() => setCopiedId(null), 1600);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">History</h1>
          <p className="mt-1 text-sm text-brand-muted">
            Revisit your past shortened prompts and saved AI chats.
          </p>
        </div>

        {/* Tabs */}
        <div className="inline-flex rounded-xl border border-brand-border bg-brand-surface p-1">
          <button
            type="button"
            onClick={() => setTab('shortened')}
            className={`px-4 py-1.5 rounded-lg text-sm font-medium transition-colors ${
              tab === 'shortened'
                ? 'bg-brand-accent text-white shadow-sm'
                : 'text-brand-muted hover:text-brand-text'
            }`}
          >
            Prompts
          </button>
          <button
            type="button"
            onClick={() => setTab('chats')}
            className={`px-4 py-1.5 rounded-lg text-sm font-medium transition-colors ${
              tab === 'chats'
                ? 'bg-brand-accent text-white shadow-sm'
                : 'text-brand-muted hover:text-brand-text'
            }`}
          >
            Chats
          </button>
        </div>
      </div>

      {loading ? (
        <div className="card p-12 flex items-center justify-center text-sm text-brand-muted">
          <span className="inline-block h-4 w-4 mr-2 animate-spin rounded-full border-2 border-brand-accent border-t-transparent" />
          Loading history...
        </div>
      ) : tab === 'shortened' ? (
        compressions.length === 0 ? (
          <div className="card p-12 text-center">
            <p className="text-sm font-medium text-brand-text">No saved prompts yet</p>
            <p className="mt-1 text-xs text-brand-muted">
              Prompts you shorten will appear here so you can view or copy them anytime.
            </p>
            <Button className="mt-4" size="sm" onClick={() => navigate('/app/compress')}>
              Shorten a prompt
            </Button>
          </div>
        ) : (
          <div className="space-y-3">
            {compressions.map((item) => {
              const expanded = expandedCompId === item.id;
              const confirming = confirmDeleteComp === item.id;
              return (
                <article key={item.id} className="card overflow-hidden">
                  <div className="p-4 sm:p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <button
                      type="button"
                      onClick={() => setExpandedCompId(expanded ? null : item.id)}
                      className="flex-1 text-left min-w-0"
                    >
                      <div className="flex flex-wrap items-center gap-2 mb-1">
                        <span className="text-xs font-medium rounded-full bg-brand-successSoft text-brand-success px-2 py-0.5 tabular-nums">
                          {item.reduction_percentage.toFixed(0)}% shorter ({item.original_tokens} → {item.compressed_tokens})
                        </span>
                        <span className="text-[11px] text-brand-muted">{formatDate(item.created_at)}</span>
                      </div>
                      <p className="text-sm text-brand-text truncate">{item.original_text}</p>
                    </button>

                    <div className="flex items-center gap-2 shrink-0">
                      {confirming ? (
                        <>
                          <Button variant="danger" size="sm" onClick={() => handleDeleteComp(item.id)}>
                            Confirm
                          </Button>
                          <Button variant="ghost" size="sm" onClick={() => setConfirmDeleteComp(null)}>
                            Cancel
                          </Button>
                        </>
                      ) : (
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={() => setConfirmDeleteComp(item.id)}
                          aria-label={`Delete compression ${item.id}`}
                        >
                          <TrashIcon width={15} height={15} />
                        </Button>
                      )}
                    </div>
                  </div>

                  {expanded && (
                    <div className="border-t border-brand-border p-4 sm:p-5 space-y-4 bg-brand-surfaceMuted/35">
                      <StatsRow
                        items={[
                          { label: 'Before', value: item.original_tokens.toLocaleString() },
                          { label: 'After', value: item.compressed_tokens.toLocaleString() },
                          { label: 'Saved', value: item.tokens_saved.toLocaleString(), highlight: 'success' },
                          { label: 'Smaller', value: `${item.reduction_percentage.toFixed(0)}%`, highlight: 'success' },
                          { label: 'Time', value: `${item.processing_time_seconds.toFixed(1)}s` },
                        ]}
                      />

                      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                        <div>
                          <div className="text-xs font-medium text-brand-muted mb-1.5">Original</div>
                          <div className="rounded-xl border border-brand-border bg-brand-bg p-3 text-xs whitespace-pre-wrap max-h-60 overflow-y-auto leading-relaxed">
                            {item.original_text}
                          </div>
                        </div>
                        <div>
                          <div className="flex items-center justify-between mb-1.5">
                            <span className="text-xs font-medium text-brand-muted">Shortened</span>
                            <button
                              type="button"
                              onClick={() => handleCopyComp(item)}
                              className="inline-flex items-center gap-1 text-xs text-brand-accent hover:underline"
                            >
                              {copiedId === item.id ? (
                                <CheckIcon width={13} height={13} />
                              ) : (
                                <CopyIcon width={13} height={13} />
                              )}
                              {copiedId === item.id ? 'Copied' : 'Copy'}
                            </button>
                          </div>
                          <div className="rounded-xl border border-brand-border bg-brand-bg p-3 text-xs whitespace-pre-wrap max-h-60 overflow-y-auto leading-relaxed">
                            {item.compressed_text}
                          </div>
                        </div>
                      </div>
                    </div>
                  )}
                </article>
              );
            })}

            <div className="flex items-center justify-between pt-2">
              <Button
                variant="secondary"
                size="sm"
                disabled={compOffset === 0}
                onClick={() => setCompOffset((o) => Math.max(0, o - PAGE_SIZE))}
              >
                Previous
              </Button>
              <span className="text-xs text-brand-muted">
                Showing {compOffset + 1}–{compOffset + compressions.length}
              </span>
              <Button
                variant="secondary"
                size="sm"
                disabled={compressions.length < PAGE_SIZE}
                onClick={() => setCompOffset((o) => o + PAGE_SIZE)}
              >
                Next
              </Button>
            </div>
          </div>
        )
      ) : chats.length === 0 ? (
        <div className="card p-12 text-center">
          <p className="text-sm font-medium text-brand-text">No conversations yet</p>
          <p className="mt-1 text-xs text-brand-muted">
            Start a chat in AI Chat and your turns will be saved here.
          </p>
          <Button className="mt-4" size="sm" onClick={() => navigate('/app/chat')}>
            Open AI Chat
          </Button>
        </div>
      ) : (
        <div className="space-y-3">
          {chats.map((chat) => {
            const expanded = expandedChatId === chat.id;
            const confirming = confirmDeleteChat === chat.id;
            const detail = chatDetails[chat.id];
            return (
              <article key={chat.id} className="card overflow-hidden">
                <div className="p-4 sm:p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                  <button
                    type="button"
                    onClick={() => handleToggleChat(chat.id)}
                    className="flex-1 text-left min-w-0"
                  >
                    <div className="flex flex-wrap items-center gap-2 mb-1">
                      <span className="text-sm font-semibold text-brand-text truncate">
                        {chat.title || 'Saved chat'}
                      </span>
                      <span className="text-xs rounded-full bg-brand-accentSoft text-brand-accent px-2 py-0.5">
                        {chat.message_count} msg{chat.message_count === 1 ? '' : 's'}
                      </span>
                      {chat.provider && (
                        <span className="text-xs text-brand-muted">
                          {chat.provider}
                          {chat.model ? ` · ${chat.model}` : ''}
                        </span>
                      )}
                    </div>
                    <p className="text-[11px] text-brand-muted">Updated {formatDate(chat.updated_at)}</p>
                  </button>

                  <div className="flex items-center gap-2 shrink-0">
                    {confirming ? (
                      <>
                        <Button variant="danger" size="sm" onClick={() => handleDeleteChat(chat.id)}>
                          Confirm
                        </Button>
                        <Button variant="ghost" size="sm" onClick={() => setConfirmDeleteChat(null)}>
                          Cancel
                        </Button>
                      </>
                    ) : (
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() => setConfirmDeleteChat(chat.id)}
                        aria-label={`Delete conversation ${chat.id}`}
                      >
                        <TrashIcon width={15} height={15} />
                      </Button>
                    )}
                  </div>
                </div>

                {expanded && (
                  <div className="border-t border-brand-border p-4 sm:p-5 space-y-4 bg-brand-surfaceMuted/35">
                    {loadingChatId === chat.id ? (
                      <div className="text-xs text-brand-muted py-4 flex items-center gap-2">
                        <span className="inline-block h-3.5 w-3.5 animate-spin rounded-full border-2 border-brand-accent border-t-transparent" />
                        Loading messages...
                      </div>
                    ) : detail ? (
                      <>
                        <div className="space-y-3 max-h-96 overflow-y-auto pr-1">
                          {detail.messages.map((m) => (
                            <div
                              key={m.id}
                              className={`flex flex-col ${m.role === 'user' ? 'items-end' : 'items-start'}`}
                            >
                              <div
                                className={`max-w-[85%] rounded-2xl px-3.5 py-2.5 text-xs sm:text-sm whitespace-pre-wrap leading-relaxed ${
                                  m.role === 'user'
                                    ? 'bg-brand-accent text-white rounded-br-md'
                                    : 'bg-brand-surface border border-brand-border text-brand-text rounded-bl-md'
                                }`}
                              >
                                {m.original_content}
                              </div>
                              {m.role === 'user' && m.reduction_percentage != null && (
                                <span className="mt-1 text-[11px] text-brand-success tabular-nums">
                                  {m.reduction_percentage.toFixed(0)}% shorter ({m.original_tokens} → {m.compressed_tokens})
                                </span>
                              )}
                            </div>
                          ))}
                        </div>
                        <div className="flex justify-end pt-2 border-t border-brand-border">
                          <Button
                            variant="secondary"
                            size="sm"
                            onClick={() => handleContinueInChat(detail)}
                          >
                            Continue in Chat
                          </Button>
                        </div>
                      </>
                    ) : null}
                  </div>
                )}
              </article>
            );
          })}

          <div className="flex items-center justify-between pt-2">
            <Button
              variant="secondary"
              size="sm"
              disabled={chatOffset === 0}
              onClick={() => setChatOffset((o) => Math.max(0, o - PAGE_SIZE))}
            >
              Previous
            </Button>
            <span className="text-xs text-brand-muted">
              Showing {chatOffset + 1}–{chatOffset + chats.length}
            </span>
            <Button
              variant="secondary"
              size="sm"
              disabled={chats.length < PAGE_SIZE}
              onClick={() => setChatOffset((o) => o + PAGE_SIZE)}
            >
              Next
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}
