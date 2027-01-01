import {
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
  type KeyboardEvent,
} from 'react';
import { sendChat } from '../api/ai';
import { extractApiError } from '../api/client';
import { compressPrompt } from '../api/compress';
import { AttachmentList } from '../components/AttachmentList';
import { Button } from '../components/Button';
import { CodeBlock } from '../components/CodeBlock';
import {
  CheckIcon,
  ChevronDownIcon,
  CloseIcon,
  CopyIcon,
  PaperclipIcon,
  SparkIcon,
} from '../components/Icons';
import { StatsRow } from '../components/StatsRow';
import { toast } from '../store/toastStore';
import type { ExtractedCodeBlockInfo, ExtractedImageInfo } from '../types/api';
import {
  ACCEPT_ATTRIBUTE,
  countWords,
  formatFileSize,
  formatSourceLabel,
  processAttachments,
  validateIncomingFiles,
} from '../utils/attachments';

interface ShortenDisplayResult {
  compressedText: string;
  originalSize: number;
  shortenedSize: number;
  saved: number;
  reductionPct: number;
  processingSeconds: number;
  codeBlocks: ExtractedCodeBlockInfo[];
  images: ExtractedImageInfo[];
  attachedFileCount: number;
}

export function CompressPage() {
  const [text, setText] = useState('');
  const [ratio, setRatio] = useState(0.5);
  const [keepCode, setKeepCode] = useState(false);
  const [keepLinks, setKeepLinks] = useState(false);
  const [phraseInput, setPhraseInput] = useState('');
  const [keepPhrases, setKeepPhrases] = useState<string[]>([]);
  const [attachments, setAttachments] = useState<File[]>([]);
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ShortenDisplayResult | null>(null);
  const [copied, setCopied] = useState(false);
  const [codeOpen, setCodeOpen] = useState(true);
  const [imagesOpen, setImagesOpen] = useState(true);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const dragDepthRef = useRef(0);

  const charCount = text.length;
  const wordCount = countWords(text);

  const addFiles = (incoming: FileList | File[] | null) => {
    if (!incoming || incoming.length === 0) return;
    const { accepted, error: fileErr } = validateIncomingFiles(Array.from(incoming), attachments);
    if (fileErr) toast.error(fileErr);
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

  const addPhrasesFromInput = (raw: string) => {
    const incoming = raw
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    if (incoming.length === 0) return;
    setKeepPhrases((prev) => {
      const existing = new Set(prev);
      const next = [...prev];
      for (const p of incoming) {
        if (!existing.has(p)) {
          existing.add(p);
          next.push(p);
        }
      }
      return next;
    });
    setPhraseInput('');
  };

  const handlePhraseKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter' || e.key === ',') {
      e.preventDefault();
      addPhrasesFromInput(phraseInput);
    } else if (e.key === 'Backspace' && !phraseInput && keepPhrases.length > 0) {
      setKeepPhrases((prev) => prev.slice(0, -1));
    }
  };

  const removePhrase = (phrase: string) => {
    setKeepPhrases((prev) => prev.filter((p) => p !== phrase));
  };

  const handleCompress = async () => {
    setError(null);
    const trimmed = text.trim();
    if (!trimmed && attachments.length === 0) {
      const msg = 'Write a prompt or attach at least one file to continue.';
      setError(msg);
      toast.error(msg);
      return;
    }

    let phrases = keepPhrases;
    if (phraseInput.trim()) {
      const extra = phraseInput
        .split(',')
        .map((s) => s.trim())
        .filter((s) => s && !phrases.includes(s));
      if (extra.length > 0) {
        phrases = [...phrases, ...extra];
        setKeepPhrases(phrases);
        setPhraseInput('');
      }
    }

    const useProtection = keepCode || keepLinks || phrases.length > 0;
    const startedAt = performance.now();
    setLoading(true);

    try {
      const outParts: string[] = [];
      let totalOriginal = 0;
      let totalShortened = 0;
      let totalSaved = 0;
      let totalTime = 0;
      let codeBlocks: ExtractedCodeBlockInfo[] = [];
      let images: ExtractedImageInfo[] = [];

      // Shorten typed prompt first if present.
      if (trimmed) {
        if (useProtection) {
          const res = await sendChat({
            prompt: trimmed,
            compression_ratio: ratio,
            preserve_code: keepCode,
            preserve_urls: keepLinks,
            protected_phrases: phrases.length > 0 ? phrases : undefined,
          });
          outParts.push(res.compressed_text);
          totalOriginal += res.original_tokens;
          totalShortened += res.compressed_tokens;
          totalSaved += res.tokens_saved;
          totalTime += res.processing_time_seconds;
        } else {
          const res = await compressPrompt({
            text: trimmed,
            compression_ratio: ratio,
          });
          outParts.push(res.compressed_text);
          totalOriginal += res.original_tokens;
          totalShortened += res.compressed_tokens;
          totalSaved += Math.max(0, res.original_tokens - res.compressed_tokens);
          totalTime += res.processing_time_seconds;
        }
      }

      // Process attached files (documents keep code and images untouched; text files are shortened).
      if (attachments.length > 0) {
        const processed = await processAttachments(attachments, ratio);
        codeBlocks = processed.codeBlocks;
        images = processed.images;
        totalOriginal += processed.docOriginalSize;
        totalShortened += processed.docShortenedSize;
        totalSaved += processed.docSaved;

        for (const section of processed.sections) {
          if (section.startsWith('[Attached file:') && processed.docOriginalSize > 0) {
            outParts.push(section);
          } else {
            // Plain text attachments get shortened through the prompt flow.
            const res = await sendChat({
              prompt: section,
              compression_ratio: ratio,
              preserve_code: true,
              preserve_urls: true,
              protected_phrases: phrases.length > 0 ? phrases : undefined,
            });
            outParts.push(res.compressed_text);
            totalOriginal += res.original_tokens;
            totalShortened += res.compressed_tokens;
            totalSaved += res.tokens_saved;
            totalTime += res.processing_time_seconds;
          }
        }
      }

      const elapsed = totalTime > 0 ? totalTime : (performance.now() - startedAt) / 1000;
      const reductionPct = totalOriginal > 0 ? Math.max(0, (totalSaved / totalOriginal) * 100) : 0;

      setResult({
        compressedText: outParts.join('\n\n'),
        originalSize: totalOriginal,
        shortenedSize: totalShortened,
        saved: totalSaved,
        reductionPct,
        processingSeconds: elapsed,
        codeBlocks,
        images,
        attachedFileCount: attachments.length,
      });
      setCodeOpen(true);
      setImagesOpen(true);
      toast.success(`Done — ${reductionPct.toFixed(0)}% shorter.`);
    } catch (err) {
      const msg = extractApiError(err);
      setError(msg);
      toast.error(msg);
    } finally {
      setLoading(false);
    }
  };

  const handleCopy = async () => {
    if (!result) return;
    await navigator.clipboard.writeText(result.compressedText);
    setCopied(true);
    toast.success('Copied to clipboard.');
    window.setTimeout(() => setCopied(false), 1800);
  };

  const detailLabel = ratio <= 0.35 ? 'Shortest' : ratio >= 0.7 ? 'Most detail' : 'Balanced';

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Shorten Prompt</h1>
        <p className="mt-1 text-sm text-brand-muted">
          Make long prompts and attached files shorter while keeping the important details intact.
        </p>
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-xl border border-brand-danger/30 bg-brand-dangerSoft px-4 py-3 text-sm text-brand-danger"
        >
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-start">
        {/* Input panel with drag & drop */}
        <section
          className="card relative p-5 sm:p-6 space-y-5 overflow-hidden"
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
                PDF, PowerPoint, Markdown, or text files
              </p>
            </div>
          )}

          <div className="flex items-center justify-between gap-2">
            <label htmlFor="compress-input" className="text-sm font-semibold">
              Your Prompt
            </label>
            <div className="text-xs text-brand-muted tabular-nums">
              {wordCount.toLocaleString()} {wordCount === 1 ? 'word' : 'words'} · {charCount.toLocaleString()} chars
            </div>
          </div>

          <textarea
            id="compress-input"
            rows={10}
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Write or paste your prompt here, or drag and drop files right into this box..."
            className="w-full resize-y rounded-xl border border-brand-border bg-brand-bg p-3.5 text-sm leading-relaxed text-brand-text placeholder:text-brand-muted focus:outline-none focus:ring-2 focus:ring-brand-accent/40 focus:border-brand-accent"
          />

          {/* Attached files */}
          <div className="space-y-2.5">
            {attachments.length > 0 && (
              <AttachmentList
                files={attachments}
                onRemove={handleRemoveFile}
                disabled={loading}
              />
            )}

            <div className="flex flex-wrap items-center gap-2">
              <input
                ref={fileInputRef}
                type="file"
                multiple
                accept={ACCEPT_ATTRIBUTE}
                onChange={handleFilePick}
                className="hidden"
              />
              <Button
                type="button"
                variant="secondary"
                size="sm"
                disabled={loading}
                onClick={() => fileInputRef.current?.click()}
              >
                <PaperclipIcon width={14} height={14} />
                Attach files
              </Button>
              <span className="text-[11px] text-brand-muted">
                You can attach multiple PDF, PowerPoint, Markdown, or text files.
              </span>
            </div>
          </div>

          {/* Detail level slider */}
          <div className="space-y-2 pt-2 border-t border-brand-border">
            <div className="flex items-center justify-between text-sm">
              <label htmlFor="compress-ratio" className="font-medium">
                Detail level
              </label>
              <span className="text-xs font-semibold text-brand-accent bg-brand-accentSoft px-2.5 py-0.5 rounded-md">
                {detailLabel} · {Math.round((1 - ratio) * 100)}% shorter
              </span>
            </div>
            <input
              id="compress-ratio"
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={ratio}
              onChange={(e) => setRatio(parseFloat(e.target.value))}
              className="w-full"
            />
            <div className="flex justify-between text-[11px] text-brand-muted">
              <span>Shortest</span>
              <span>Balanced</span>
              <span>Most detail</span>
            </div>
          </div>

          {/* Keep options */}
          <div className="pt-2 border-t border-brand-border space-y-3">
            <div className="flex flex-wrap gap-4">
              <label className="inline-flex items-center gap-2 text-sm cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={keepCode}
                  onChange={(e) => setKeepCode(e.target.checked)}
                  className="h-4 w-4 rounded accent-[#F97316]"
                />
                Keep code intact
              </label>
              <label className="inline-flex items-center gap-2 text-sm cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={keepLinks}
                  onChange={(e) => setKeepLinks(e.target.checked)}
                  className="h-4 w-4 rounded accent-[#F97316]"
                />
                Keep links intact
              </label>
            </div>

            <div>
              <label htmlFor="keep-phrases" className="block text-xs font-medium text-brand-muted mb-1.5">
                Words or phrases to keep unchanged
              </label>
              <div className="flex flex-wrap items-center gap-1.5 rounded-xl border border-brand-border bg-brand-bg px-2.5 py-2 focus-within:ring-2 focus-within:ring-brand-accent/40 focus-within:border-brand-accent">
                {keepPhrases.map((phrase) => (
                  <span
                    key={phrase}
                    className="inline-flex items-center gap-1 rounded-lg bg-brand-accentSoft text-brand-accent px-2 py-0.5 text-xs font-medium"
                  >
                    {phrase}
                    <button
                      type="button"
                      onClick={() => removePhrase(phrase)}
                      className="hover:opacity-75"
                      aria-label={`Remove ${phrase}`}
                    >
                      <CloseIcon width={12} height={12} />
                    </button>
                  </span>
                ))}
                <input
                  id="keep-phrases"
                  type="text"
                  value={phraseInput}
                  onChange={(e) => setPhraseInput(e.target.value)}
                  onKeyDown={handlePhraseKeyDown}
                  onBlur={() => addPhrasesFromInput(phraseInput)}
                  placeholder={keepPhrases.length === 0 ? 'Type a phrase and press Enter...' : 'Add more...'}
                  className="flex-1 min-w-[140px] bg-transparent text-sm text-brand-text placeholder:text-brand-muted focus:outline-none py-0.5"
                />
              </div>
            </div>
          </div>

          <div className="flex items-center justify-end gap-3 pt-1">
            {(text || attachments.length > 0) && (
              <Button
                type="button"
                variant="ghost"
                onClick={() => {
                  setText('');
                  setAttachments([]);
                  setResult(null);
                  setError(null);
                }}
              >
                Clear
              </Button>
            )}
            <Button
              type="button"
              size="lg"
              loading={loading}
              onClick={handleCompress}
              className="min-w-[150px]"
            >
              <SparkIcon width={16} height={16} />
              {loading ? 'Working...' : 'Shorten'}
            </Button>
          </div>
        </section>

        {/* Output panel */}
        <section className="card p-5 sm:p-6 space-y-5">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-sm font-semibold">Shortened Result</h2>
            <Button
              type="button"
              variant="secondary"
              size="sm"
              disabled={!result}
              onClick={handleCopy}
            >
              {copied ? <CheckIcon width={14} height={14} /> : <CopyIcon width={14} height={14} />}
              {copied ? 'Copied' : 'Copy'}
            </Button>
          </div>

          {result ? (
            <>
              <StatsRow
                items={[
                  { label: 'Before', value: result.originalSize.toLocaleString() },
                  { label: 'After', value: result.shortenedSize.toLocaleString() },
                  { label: 'Saved', value: result.saved.toLocaleString(), highlight: 'success' },
                  {
                    label: 'Smaller',
                    value: `${result.reductionPct.toFixed(0)}%`,
                    highlight: 'success',
                  },
                  { label: 'Time', value: `${result.processingSeconds.toFixed(1)}s` },
                ]}
              />

              <div className="rounded-xl border border-brand-border bg-brand-surfaceMuted p-4 min-h-[260px] max-h-[520px] overflow-y-auto whitespace-pre-wrap text-sm leading-relaxed text-brand-text">
                {result.compressedText}
              </div>

              {result.codeBlocks.length > 0 && (
                <div className="rounded-xl border border-brand-border overflow-hidden">
                  <button
                    type="button"
                    onClick={() => setCodeOpen((v) => !v)}
                    className="w-full px-4 py-3 flex items-center justify-between text-left text-xs font-semibold hover:bg-brand-surfaceMuted/60 transition-colors"
                  >
                    <span>Kept code blocks ({result.codeBlocks.length})</span>
                    <ChevronDownIcon
                      width={15}
                      height={15}
                      className={`text-brand-muted transition-transform ${codeOpen ? 'rotate-180' : ''}`}
                    />
                  </button>
                  {codeOpen && (
                    <div className="p-4 pt-0 space-y-3">
                      {result.codeBlocks.map((block, i) => (
                        <CodeBlock
                          key={`${block.source}-${block.order}-${i}`}
                          code={block.content}
                          language={block.language}
                          source={formatSourceLabel(block.source)}
                        />
                      ))}
                    </div>
                  )}
                </div>
              )}

              {result.images.length > 0 && (
                <div className="rounded-xl border border-brand-border overflow-hidden">
                  <button
                    type="button"
                    onClick={() => setImagesOpen((v) => !v)}
                    className="w-full px-4 py-3 flex items-center justify-between text-left text-xs font-semibold hover:bg-brand-surfaceMuted/60 transition-colors"
                  >
                    <span>Kept images ({result.images.length})</span>
                    <ChevronDownIcon
                      width={15}
                      height={15}
                      className={`text-brand-muted transition-transform ${imagesOpen ? 'rotate-180' : ''}`}
                    />
                  </button>
                  {imagesOpen && (
                    <div className="p-4 pt-0 grid grid-cols-1 sm:grid-cols-2 gap-3">
                      {result.images.map((img, i) => {
                        const mime = img.image_format === 'jpg' ? 'jpeg' : img.image_format || 'png';
                        return (
                          <div
                            key={`${img.source}-${img.order}-${i}`}
                            className="rounded-xl border border-brand-border bg-brand-surfaceMuted overflow-hidden"
                          >
                            {img.resolved && img.data_base64 ? (
                              <div className="aspect-video bg-brand-bg flex items-center justify-center p-2">
                                <img
                                  src={`data:image/${mime};base64,${img.data_base64}`}
                                  alt={`Image from ${formatSourceLabel(img.source)}`}
                                  className="max-h-full max-w-full object-contain rounded"
                                />
                              </div>
                            ) : (
                              <div className="aspect-video bg-brand-bg flex items-center justify-center p-3 text-center text-xs text-brand-muted">
                                Image link not found
                              </div>
                            )}
                            <div className="px-3 py-2 text-[11px] flex items-center justify-between border-t border-brand-border">
                              <span className="font-medium truncate">
                                {formatSourceLabel(img.source) || 'Image'}
                              </span>
                              <span className="text-brand-muted shrink-0">
                                {img.resolved ? formatFileSize(img.size_bytes) : 'Missing'}
                              </span>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}
            </>
          ) : (
            <div className="rounded-xl border border-dashed border-brand-border bg-brand-surfaceMuted/50 min-h-[340px] flex flex-col items-center justify-center p-8 text-center">
              <div className="h-11 w-11 rounded-xl bg-brand-accentSoft text-brand-accent flex items-center justify-center mb-3">
                <SparkIcon width={20} height={20} />
              </div>
              <p className="text-sm font-medium text-brand-text">Ready when you are</p>
              <p className="mt-1 text-xs text-brand-muted max-w-xs">
                Write a prompt or attach files on the left, then click Shorten to see your cleaner version.
              </p>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
