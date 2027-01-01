import {
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
  type KeyboardEvent,
} from 'react';
import { listProviders, sendChat } from '../api/ai';
import { extractApiError } from '../api/client';
import { AttachmentList } from '../components/AttachmentList';
import { Button } from '../components/Button';
import {
  ChevronDownIcon,
  FileIcon,
  PaperclipIcon,
  SendIcon,
  SparkIcon,
} from '../components/Icons';
import { useChatStore, type LocalChatBubble } from '../store/chatStore';
import { toast } from '../store/toastStore';
import type { ChatMessageInput, ProviderInfo, ProviderName } from '../types/api';
import {
  ACCEPT_ATTRIBUTE,
  processAttachments,
  validateIncomingFiles,
} from '../utils/attachments';

let localMsgCounter = 1;
const makeId = (prefix: string) => `${prefix}-${Date.now()}-${localMsgCounter++}`;

export function ChatPage() {
  const { activeConversationId, bubbles, setActiveConversation, appendBubbles, resetConversation } =
    useChatStore();

  const [providers, setProviders] = useState<ProviderInfo[]>([]);
  const [provider, setProvider] = useState<ProviderName>('openai');
  // Key stays only in this tab's state — never saved or logged.
  const [apiKey, setApiKey] = useState('');
  const [modelName, setModelName] = useState('');
  const [extraInstructions, setExtraInstructions] = useState('');
  const [ratio, setRatio] = useState(0.5);
  const [creativity, setCreativity] = useState(0.7);
  const [maxLength, setMaxLength] = useState(1024);
  const [keepCode, setKeepCode] = useState(true);
  const [keepLinks, setKeepLinks] = useState(true);
  const [moreOptionsOpen, setMoreOptionsOpen] = useState(false);

  const [prompt, setPrompt] = useState('');
  const [attachments, setAttachments] = useState<File[]>([]);
  const [dragging, setDragging] = useState(false);
  const [sending, setSending] = useState(false);
  const [statusLabel, setStatusLabel] = useState('Working...');
  const [expandedPreview, setExpandedPreview] = useState<Record<string, boolean>>({});

  const bottomRef = useRef<HTMLDivElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const dragDepthRef = useRef(0);

  useEffect(() => {
    let mounted = true;
    listProviders()
      .then((list) => {
        if (!mounted || list.length === 0) return;
        setProviders(list);
        setProvider((current) =>
          list.some((p) => p.provider === current) ? current : list[0].provider,
        );
      })
      .catch((err) => {
        if (mounted) toast.error(extractApiError(err));
      });
    return () => {
      mounted = false;
    };
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [bubbles.length, sending]);

  const selectedProvider = providers.find((p) => p.provider === provider);

  const addFiles = (incoming: FileList | File[] | null) => {
    if (!incoming || incoming.length === 0) return;
    const { accepted, error } = validateIncomingFiles(Array.from(incoming), attachments);
    if (error) toast.error(error);
    if (accepted.length > 0) {
      setAttachments((prev) => [...prev, ...accepted]);
    }
  };

  const handleFilePick = (e: ChangeEvent<HTMLInputElement>) => {
    addFiles(e.target.files);
    e.target.value = '';
  };

  const handleRemoveFile = (index: number) => {
    setAttachments((prev) => prev.filter((_, i) => i !== index));
  };

  const handleDragEnter = (e: DragEvent<HTMLElement>) => {
    if (!e.dataTransfer.types.includes('Files')) return;
    e.preventDefault();
    dragDepthRef.current += 1;
    setDragging(true);
  };

  const handleDragOver = (e: DragEvent<HTMLElement>) => {
    if (!e.dataTransfer.types.includes('Files')) return;
    e.preventDefault();
  };

  const handleDragLeave = (e: DragEvent<HTMLElement>) => {
    if (!e.dataTransfer.types.includes('Files')) return;
    e.preventDefault();
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
    if (dragDepthRef.current === 0) setDragging(false);
  };

  const handleDrop = (e: DragEvent<HTMLElement>) => {
    e.preventDefault();
    dragDepthRef.current = 0;
    setDragging(false);
    addFiles(e.dataTransfer.files);
  };

  const togglePreview = (id: string) => {
    setExpandedPreview((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const buildHistory = (): ChatMessageInput[] => {
    return bubbles
      .filter((b): b is LocalChatBubble & { role: 'user' | 'assistant' } =>
        b.role === 'user' || b.role === 'assistant',
      )
      .map((b) => ({
        role: b.role,
        content: b.role === 'user' ? b.compressedContent || b.content : b.content,
      }));
  };

  const handleSend = async () => {
    const trimmed = prompt.trim();
    if ((!trimmed && attachments.length === 0) || sending) return;

    const filesToSend = [...attachments];
    const displayText = trimmed || `Shared ${filesToSend.length} attached file${filesToSend.length === 1 ? '' : 's'}.`;

    setSending(true);
    setPrompt('');
    setAttachments([]);

    try {
      let combinedPrompt = trimmed;
      let docOriginal = 0;
      let docShortened = 0;
      let docSaved = 0;
      const attachedNames: string[] = [];

      if (filesToSend.length > 0) {
        setStatusLabel(
          filesToSend.length === 1 ? 'Reading attached file...' : `Reading ${filesToSend.length} attached files...`,
        );
        const processed = await processAttachments(filesToSend, ratio);
        attachedNames.push(...processed.fileNames);
        docOriginal = processed.docOriginalSize;
        docShortened = processed.docShortenedSize;
        docSaved = processed.docSaved;

        const parts: string[] = [];
        if (trimmed) parts.push(trimmed);
        parts.push(...processed.sections);
        combinedPrompt = parts.join('\n\n').trim() || displayText;
      }

      setStatusLabel(apiKey.trim() ? 'Shortening & writing reply...' : 'Shortening your message...');

      const res = await sendChat({
        prompt: combinedPrompt,
        conversation_id: activeConversationId ?? undefined,
        compression_ratio: ratio,
        api_key: apiKey.trim() || undefined,
        provider: apiKey.trim() ? provider : undefined,
        model: modelName.trim() || undefined,
        system_prompt: extraInstructions.trim() || undefined,
        history: activeConversationId ? undefined : buildHistory(),
        temperature: creativity,
        max_tokens: maxLength,
        preserve_code: keepCode,
        preserve_urls: keepLinks,
      });

      if (res.conversation_id != null && res.conversation_id !== activeConversationId) {
        setActiveConversation(res.conversation_id);
      }

      const totalOriginal = res.original_tokens + docOriginal;
      const totalShortened = res.compressed_tokens + docShortened;
      const totalSaved = Math.max(res.tokens_saved + docSaved, totalOriginal - totalShortened);
      const totalReduction =
        totalOriginal > 0 ? Math.max(0, (totalSaved / totalOriginal) * 100) : res.reduction_percentage;

      const userBubble: LocalChatBubble = {
        id: makeId('user'),
        role: 'user',
        content: displayText,
        compressedContent: res.compressed_text,
        originalTokens: totalOriginal,
        compressedTokens: totalShortened,
        tokensSaved: totalSaved,
        reductionPct: docOriginal > 0 ? totalReduction : res.reduction_percentage,
        attachedFiles: attachedNames.length > 0 ? attachedNames : undefined,
      };

      if (res.ai_called && res.response_text != null) {
        const assistantBubble: LocalChatBubble = {
          id: makeId('assistant'),
          role: 'assistant',
          content: res.response_text,
          provider: res.provider,
          model: res.model,
          usage: res.usage,
        };
        appendBubbles(userBubble, assistantBubble);
        toast.success(`Reply ready · ${userBubble.reductionPct!.toFixed(0)}% shorter.`);
      } else {
        const noticeBubble: LocalChatBubble = {
          id: makeId('notice'),
          role: 'notice',
          content: 'Shortened only — add a provider key to get an AI reply.',
        };
        appendBubbles(userBubble, noticeBubble);
        toast.info('Shortened only — add a provider key to get a reply.');
      }
    } catch (err) {
      setPrompt(trimmed);
      setAttachments(filesToSend);
      toast.error(extractApiError(err));
    } finally {
      setSending(false);
      setStatusLabel('Working...');
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const handleNewChat = () => {
    resetConversation();
    setExpandedPreview({});
    setAttachments([]);
  };

  const detailLabel = ratio <= 0.35 ? 'Shortest' : ratio >= 0.7 ? 'Most detail' : 'Balanced';

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">AI Chat</h1>
          <p className="mt-1 text-sm text-brand-muted">
            Write a message and attach files anytime. Everything is neatly shortened before sending.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button type="button" variant="secondary" size="sm" onClick={handleNewChat}>
            New chat
          </Button>
        </div>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-[310px_1fr] gap-5 items-start">
        {/* Settings panel */}
        <aside className="card p-5 space-y-4">
          <h2 className="text-sm font-semibold">Chat Settings</h2>

          <div>
            <label htmlFor="chat-provider" className="block text-xs font-medium text-brand-muted mb-1">
              Assistant
            </label>
            <select
              id="chat-provider"
              value={provider}
              onChange={(e) => setProvider(e.target.value as ProviderName)}
              className="w-full rounded-xl border border-brand-border bg-brand-bg px-3 py-2 text-sm text-brand-text focus:outline-none focus:ring-2 focus:ring-brand-accent/40 focus:border-brand-accent"
            >
              {providers.length === 0 ? (
                <option value="openai">OpenAI</option>
              ) : (
                providers.map((p) => (
                  <option key={p.provider} value={p.provider}>
                    {p.display_name}
                  </option>
                ))
              )}
            </select>
          </div>

          <div>
            <label htmlFor="chat-apikey" className="block text-xs font-medium text-brand-muted mb-1">
              Provider key <span className="opacity-70">(optional)</span>
            </label>
            <input
              id="chat-apikey"
              type="password"
              autoComplete="off"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder="Paste your key to get replies"
              className="w-full rounded-xl border border-brand-border bg-brand-bg px-3 py-2 text-sm text-brand-text placeholder:text-brand-muted focus:outline-none focus:ring-2 focus:ring-brand-accent/40 focus:border-brand-accent"
            />
            <p className="mt-1 text-[11px] text-brand-muted">
              {apiKey.trim()
                ? 'Stays only in this tab while it is open.'
                : 'Leave empty to shorten your prompt without calling an AI.'}
            </p>
          </div>

          <div>
            <label htmlFor="chat-model" className="block text-xs font-medium text-brand-muted mb-1">
              Model <span className="opacity-70">(optional)</span>
            </label>
            <input
              id="chat-model"
              type="text"
              value={modelName}
              onChange={(e) => setModelName(e.target.value)}
              placeholder={selectedProvider?.default_model || 'Default'}
              className="w-full rounded-xl border border-brand-border bg-brand-bg px-3 py-2 text-sm text-brand-text placeholder:text-brand-muted focus:outline-none focus:ring-2 focus:ring-brand-accent/40 focus:border-brand-accent"
            />
          </div>

          <div className="space-y-1.5 pt-2 border-t border-brand-border">
            <div className="flex items-center justify-between text-xs">
              <label htmlFor="chat-ratio" className="font-medium text-brand-muted">
                Detail level
              </label>
              <span className="text-xs font-semibold text-brand-accent">{detailLabel}</span>
            </div>
            <input
              id="chat-ratio"
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={ratio}
              onChange={(e) => setRatio(parseFloat(e.target.value))}
              className="w-full"
            />
            <div className="flex justify-between text-[10px] text-brand-muted">
              <span>Shorter</span>
              <span>More detail</span>
            </div>
          </div>

          <div className="flex flex-wrap gap-4 text-xs">
            <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={keepCode}
                onChange={(e) => setKeepCode(e.target.checked)}
                className="h-3.5 w-3.5 rounded accent-[#F97316]"
              />
              Keep code intact
            </label>
            <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={keepLinks}
                onChange={(e) => setKeepLinks(e.target.checked)}
                className="h-3.5 w-3.5 rounded accent-[#F97316]"
              />
              Keep links intact
            </label>
          </div>

          {/* Collapsible extra options */}
          <div className="pt-2 border-t border-brand-border">
            <button
              type="button"
              onClick={() => setMoreOptionsOpen((v) => !v)}
              className="w-full flex items-center justify-between text-xs font-medium text-brand-muted hover:text-brand-text transition-colors py-1"
            >
              <span>More options</span>
              <ChevronDownIcon
                width={15}
                height={15}
                className={`transition-transform ${moreOptionsOpen ? 'rotate-180' : ''}`}
              />
            </button>

            {moreOptionsOpen && (
              <div className="mt-3 space-y-3">
                <div>
                  <label htmlFor="chat-extra" className="block text-xs font-medium text-brand-muted mb-1">
                    Extra instructions
                  </label>
                  <textarea
                    id="chat-extra"
                    rows={3}
                    value={extraInstructions}
                    onChange={(e) => setExtraInstructions(e.target.value)}
                    placeholder="Guide the tone or style of replies..."
                    className="w-full rounded-xl border border-brand-border bg-brand-bg p-2.5 text-xs text-brand-text placeholder:text-brand-muted focus:outline-none focus:ring-2 focus:ring-brand-accent/40 focus:border-brand-accent"
                  />
                </div>

                <div className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <label htmlFor="chat-creativity" className="text-brand-muted">
                      Creativity
                    </label>
                    <span className="text-brand-text font-medium">
                      {creativity <= 0.4 ? 'Focused' : creativity >= 1.2 ? 'Very creative' : 'Balanced'}
                    </span>
                  </div>
                  <input
                    id="chat-creativity"
                    type="range"
                    min={0}
                    max={2}
                    step={0.1}
                    value={creativity}
                    onChange={(e) => setCreativity(parseFloat(e.target.value))}
                    className="w-full"
                  />
                </div>

                <div className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <label htmlFor="chat-maxlength" className="text-brand-muted">
                      Max reply length
                    </label>
                    <span className="text-brand-text font-medium">
                      {maxLength <= 512 ? 'Short' : maxLength >= 2048 ? 'Long' : 'Medium'}
                    </span>
                  </div>
                  <input
                    id="chat-maxlength"
                    type="range"
                    min={128}
                    max={4096}
                    step={128}
                    value={maxLength}
                    onChange={(e) => setMaxLength(parseInt(e.target.value, 10))}
                    className="w-full"
                  />
                </div>
              </div>
            )}
          </div>
        </aside>

        {/* Conversation panel with drag-and-drop */}
        <section
          className="card relative flex flex-col min-h-[540px] max-h-[75vh] overflow-hidden"
          onDragEnter={handleDragEnter}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
        >
          {dragging && (
            <div className="absolute inset-0 z-20 flex flex-col items-center justify-center bg-brand-surface/92 backdrop-blur-sm border-2 border-dashed border-brand-accent rounded-xl m-2 pointer-events-none">
              <div className="h-12 w-12 rounded-2xl bg-brand-accentSoft text-brand-accent flex items-center justify-center mb-3">
                <PaperclipIcon width={22} height={22} />
              </div>
              <p className="text-sm font-semibold text-brand-text">Drop files to attach</p>
              <p className="mt-1 text-xs text-brand-muted">
                Add one or more PDF, PowerPoint, Markdown, or text files
              </p>
            </div>
          )}

          <div className="flex-1 overflow-y-auto p-4 sm:p-6 space-y-4">
            {bubbles.length === 0 ? (
              <div className="h-full min-h-[320px] flex flex-col items-center justify-center text-center px-4">
                <div className="h-11 w-11 rounded-xl bg-brand-accentSoft text-brand-accent flex items-center justify-center mb-3">
                  <SparkIcon width={20} height={20} />
                </div>
                <p className="text-sm font-medium">How can I help today?</p>
                <p className="mt-1 text-xs text-brand-muted max-w-sm">
                  Type a message below or drag and drop multiple files to include them automatically.
                </p>
              </div>
            ) : (
              bubbles.map((b) => {
                if (b.role === 'user') {
                  const hasStats =
                    b.originalTokens != null &&
                    b.compressedTokens != null &&
                    b.reductionPct != null;
                  const showPreview = Boolean(expandedPreview[b.id]);

                  return (
                    <div key={b.id} className="flex flex-col items-end gap-1.5">
                      {b.attachedFiles && b.attachedFiles.length > 0 && (
                        <div className="flex flex-wrap justify-end gap-1.5 max-w-[85%]">
                          {b.attachedFiles.map((name, idx) => (
                            <span
                              key={`${b.id}-file-${idx}`}
                              className="inline-flex items-center gap-1.5 rounded-lg border border-brand-border bg-brand-surfaceMuted px-2.5 py-1 text-[11px] font-medium text-brand-text"
                            >
                              <FileIcon width={12} height={12} className="text-brand-accent shrink-0" />
                              <span className="truncate max-w-[180px]">{name}</span>
                            </span>
                          ))}
                        </div>
                      )}

                      <div className="max-w-[85%] rounded-2xl rounded-br-md bg-brand-accent text-white px-4 py-3 text-sm whitespace-pre-wrap leading-relaxed shadow-sm">
                        {b.content}
                      </div>

                      {hasStats && (
                        <div className="flex flex-wrap items-center justify-end gap-2 text-[11px]">
                          <span className="inline-flex items-center gap-1 rounded-full bg-brand-successSoft text-brand-success border border-brand-success/20 px-2.5 py-0.5 font-medium tabular-nums">
                            {b.reductionPct!.toFixed(0)}% shorter ({b.originalTokens} → {b.compressedTokens})
                          </span>
                          {b.compressedContent && (
                            <button
                              type="button"
                              onClick={() => togglePreview(b.id)}
                              className="text-brand-muted hover:text-brand-text underline underline-offset-2"
                            >
                              {showPreview ? 'Hide shortened version' : 'View shortened version'}
                            </button>
                          )}
                        </div>
                      )}

                      {showPreview && b.compressedContent && (
                        <div className="max-w-[85%] rounded-xl border border-brand-border bg-brand-surfaceMuted px-3.5 py-2.5 text-xs text-brand-muted whitespace-pre-wrap leading-relaxed">
                          <div className="font-medium text-brand-text mb-1">Shortened text sent</div>
                          {b.compressedContent}
                        </div>
                      )}
                    </div>
                  );
                }

                if (b.role === 'notice') {
                  return (
                    <div key={b.id} className="flex justify-start">
                      <div className="max-w-[85%] rounded-xl border border-brand-accent/25 bg-brand-accentSoft px-4 py-2.5 text-xs text-brand-text">
                        {b.content}
                      </div>
                    </div>
                  );
                }

                return (
                  <div key={b.id} className="flex flex-col items-start gap-1">
                    <div className="max-w-[85%] rounded-2xl rounded-bl-md bg-brand-surfaceMuted border border-brand-border px-4 py-3 text-sm whitespace-pre-wrap leading-relaxed text-brand-text">
                      {b.content}
                    </div>
                    {(b.provider || b.model) && (
                      <span className="text-[11px] text-brand-muted px-1">
                        {[b.provider, b.model].filter(Boolean).join(' · ')}
                      </span>
                    )}
                  </div>
                );
              })
            )}

            {sending && (
              <div className="flex justify-start">
                <div className="rounded-2xl bg-brand-surfaceMuted border border-brand-border px-4 py-2.5 text-xs text-brand-muted inline-flex items-center gap-2">
                  <span className="inline-block h-3.5 w-3.5 animate-spin rounded-full border-2 border-brand-accent border-t-transparent" />
                  {statusLabel}
                </div>
              </div>
            )}
            <div ref={bottomRef} />
          </div>

          {/* Composer bar */}
          <div className="border-t border-brand-border p-3 sm:p-4 bg-brand-surface space-y-2.5">
            {attachments.length > 0 && (
              <AttachmentList
                files={attachments}
                onRemove={handleRemoveFile}
                disabled={sending}
              />
            )}

            <div className="flex items-end gap-2">
              <input
                ref={fileInputRef}
                type="file"
                multiple
                accept={ACCEPT_ATTRIBUTE}
                onChange={handleFilePick}
                className="hidden"
              />
              <button
                type="button"
                disabled={sending}
                onClick={() => fileInputRef.current?.click()}
                className="h-[46px] w-[46px] shrink-0 rounded-xl border border-brand-border bg-brand-bg text-brand-muted hover:text-brand-accent hover:border-brand-accent/60 hover:bg-brand-accentSoft/40 flex items-center justify-center transition-colors disabled:opacity-50"
                title="Attach files"
                aria-label="Attach files"
              >
                <PaperclipIcon width={18} height={18} />
              </button>

              <textarea
                rows={2}
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Write your message or drop files here..."
                className="flex-1 resize-none rounded-xl border border-brand-border bg-brand-bg px-3.5 py-2.5 text-sm text-brand-text placeholder:text-brand-muted focus:outline-none focus:ring-2 focus:ring-brand-accent/40 focus:border-brand-accent"
              />

              <Button
                type="button"
                loading={sending}
                disabled={!prompt.trim() && attachments.length === 0}
                onClick={handleSend}
                className="h-[46px] px-4 shrink-0"
              >
                {!sending && <SendIcon width={16} height={16} />}
                <span className="hidden sm:inline">Send</span>
              </Button>
            </div>
            <p className="text-[11px] text-brand-muted px-1">
              Supports multiple PDF, PowerPoint, Markdown, and text files.
            </p>
          </div>
        </section>
      </div>
    </div>
  );
}
