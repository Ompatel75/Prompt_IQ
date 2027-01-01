import { useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import { extractApiError } from '../api/client';
import { compressFile } from '../api/files';
import { AttachmentList } from '../components/AttachmentList';
import { Button } from '../components/Button';
import { CodeBlock } from '../components/CodeBlock';
import {
  CheckIcon,
  ChevronDownIcon,
  CopyIcon,
  SparkIcon,
  UploadIcon,
} from '../components/Icons';
import { StatsRow } from '../components/StatsRow';
import { toast } from '../store/toastStore';
import type { FileCompressResponse } from '../types/api';
import {
  formatFileSize,
  formatSourceLabel,
  isDocumentAttachment,
} from '../utils/attachments';

const DOC_ACCEPT = '.pdf,.pptx,.md,.markdown';

export function FilesPage() {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [dragging, setDragging] = useState(false);
  const [detailRate, setDetailRate] = useState(0.5);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<FileCompressResponse[]>([]);
  const [copiedIdx, setCopiedIdx] = useState<number | null>(null);
  const [openSections, setOpenSections] = useState<Record<string, boolean>>({});

  const addFiles = (incoming: FileList | File[] | null) => {
    setError(null);
    if (!incoming || incoming.length === 0) return;
    const list = Array.from(incoming);
    const valid: File[] = [];
    let rejected = false;

    for (const file of list) {
      if (!isDocumentAttachment(file)) {
        rejected = true;
        continue;
      }
      if (!selectedFiles.some((f) => f.name === file.name && f.size === file.size)) {
        valid.push(file);
      }
    }

    if (rejected) {
      const msg = 'Please choose PDF, PowerPoint, or Markdown files.';
      setError(msg);
      toast.error(msg);
    }
    if (valid.length > 0) {
      setSelectedFiles((prev) => [...prev, ...valid]);
      setResults([]);
    }
  };

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    addFiles(e.target.files);
    e.target.value = '';
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    addFiles(e.dataTransfer.files);
  };

  const handleRemoveFile = (index: number) => {
    setSelectedFiles((prev) => prev.filter((_, i) => i !== index));
  };

  const handleProcess = async () => {
    if (selectedFiles.length === 0) {
      toast.error('Choose at least one file first.');
      return;
    }
    setError(null);
    setLoading(true);
    try {
      const processed: FileCompressResponse[] = [];
      for (const file of selectedFiles) {
        const res = await compressFile(file, detailRate);
        processed.push(res);
      }
      setResults(processed);
      const initialOpen: Record<string, boolean> = {};
      processed.forEach((_, idx) => {
        initialOpen[`code-${idx}`] = true;
        initialOpen[`img-${idx}`] = true;
      });
      setOpenSections(initialOpen);
      toast.success(
        processed.length === 1
          ? `Done — ${processed[0].filename} is ${processed[0].reduction_pct.toFixed(0)}% shorter.`
          : `Done — shortened ${processed.length} files.`,
      );
    } catch (err) {
      const msg = extractApiError(err);
      setError(msg);
      toast.error(msg);
    } finally {
      setLoading(false);
    }
  };

  const handleCopy = async (text: string, idx: number) => {
    await navigator.clipboard.writeText(text);
    setCopiedIdx(idx);
    toast.success('Copied to clipboard.');
    window.setTimeout(() => setCopiedIdx(null), 1800);
  };

  const toggleSection = (key: string) => {
    setOpenSections((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const detailLabel = detailRate <= 0.35 ? 'Shortest' : detailRate >= 0.7 ? 'Most detail' : 'Balanced';

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Shorten Files</h1>
        <p className="mt-1 text-sm text-brand-muted">
          Add one or more PDF, PowerPoint, or Markdown documents. Text is shortened while code and images stay unchanged.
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

      <section className="card p-5 sm:p-6 space-y-5">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              inputRef.current?.click();
            }
          }}
          className={`rounded-xl border-2 border-dashed p-8 text-center cursor-pointer transition-colors ${
            dragging
              ? 'border-brand-accent bg-brand-accentSoft'
              : 'border-brand-border bg-brand-surfaceMuted/50 hover:border-brand-accent/60'
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            multiple
            accept={DOC_ACCEPT}
            onChange={handleFileChange}
            className="hidden"
          />

          <div className="mx-auto h-12 w-12 rounded-xl bg-brand-accentSoft text-brand-accent flex items-center justify-center mb-3">
            <UploadIcon width={22} height={22} />
          </div>

          <p className="text-sm font-medium text-brand-text">
            Drag and drop files here, or <span className="text-brand-accent">browse</span>
          </p>
          <p className="mt-1 text-xs text-brand-muted">
            Supports multiple PDF, PowerPoint, and Markdown files
          </p>
        </div>

        {selectedFiles.length > 0 && (
          <AttachmentList files={selectedFiles} onRemove={handleRemoveFile} disabled={loading} />
        )}

        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
          <div className="flex-1 max-w-md space-y-2">
            <div className="flex items-center justify-between text-sm">
              <label htmlFor="file-detail-rate" className="font-medium">
                Detail level
              </label>
              <span className="text-xs font-semibold text-brand-accent bg-brand-accentSoft px-2.5 py-0.5 rounded-md">
                {detailLabel}
              </span>
            </div>
            <input
              id="file-detail-rate"
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={detailRate}
              onChange={(e) => setDetailRate(parseFloat(e.target.value))}
              className="w-full"
            />
            <div className="flex justify-between text-[11px] text-brand-muted">
              <span>Shortest</span>
              <span>Balanced</span>
              <span>Most detail</span>
            </div>
          </div>

          <Button
            type="button"
            size="lg"
            loading={loading}
            disabled={selectedFiles.length === 0}
            onClick={handleProcess}
            className="min-w-[190px]"
          >
            <SparkIcon width={16} height={16} />
            {loading
              ? 'Working...'
              : selectedFiles.length > 1
                ? `Shorten ${selectedFiles.length} Files`
                : 'Shorten Document'}
          </Button>
        </div>
      </section>

      {results.map((result, idx) => {
        const codeOpen = Boolean(openSections[`code-${idx}`]);
        const imagesOpen = Boolean(openSections[`img-${idx}`]);
        return (
          <div key={`${result.filename}-${idx}`} className="space-y-4">
            <section className="card p-5 sm:p-6 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-base font-semibold">{result.filename}</h2>
                  <p className="text-xs text-brand-muted mt-0.5">
                    {result.text_segments} text {result.text_segments === 1 ? 'part' : 'parts'} ·{' '}
                    {result.untouched_code_segments} code · {result.untouched_image_segments} images ·{' '}
                    {result.untouched_table_segments} tables
                  </p>
                </div>
                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  onClick={() => handleCopy(result.compressed_text, idx)}
                >
                  {copiedIdx === idx ? <CheckIcon width={14} height={14} /> : <CopyIcon width={14} height={14} />}
                  {copiedIdx === idx ? 'Copied' : 'Copy Text'}
                </Button>
              </div>

              <StatsRow
                items={[
                  { label: 'Before', value: result.original_tokens.toLocaleString() },
                  { label: 'After', value: result.compressed_tokens.toLocaleString() },
                  {
                    label: 'Saved',
                    value: result.tokens_saved.toLocaleString(),
                    highlight: 'success',
                  },
                  {
                    label: 'Smaller',
                    value: `${result.reduction_pct.toFixed(0)}%`,
                    highlight: 'success',
                  },
                  {
                    label: 'Kept intact',
                    value: `${result.untouched_code_segments} code, ${result.untouched_image_segments} img`,
                  },
                ]}
              />

              <div className="rounded-xl border border-brand-border bg-brand-surfaceMuted p-4 max-h-[460px] overflow-y-auto whitespace-pre-wrap text-sm leading-relaxed">
                {result.compressed_text}
              </div>
            </section>

            {result.code_blocks.length > 0 && (
              <section className="card overflow-hidden">
                <button
                  type="button"
                  onClick={() => toggleSection(`code-${idx}`)}
                  className="w-full px-5 sm:px-6 py-4 flex items-center justify-between text-left hover:bg-brand-surfaceMuted/50 transition-colors"
                >
                  <span className="font-semibold text-sm">
                    Kept code blocks ({result.code_blocks.length})
                  </span>
                  <ChevronDownIcon
                    width={17}
                    height={17}
                    className={`text-brand-muted transition-transform ${codeOpen ? 'rotate-180' : ''}`}
                  />
                </button>
                {codeOpen && (
                  <div className="px-5 sm:px-6 pb-6 space-y-4 border-t border-brand-border pt-4">
                    {result.code_blocks.map((block, bIdx) => (
                      <CodeBlock
                        key={`${block.source}-${block.order}-${bIdx}`}
                        code={block.content}
                        language={block.language}
                        source={formatSourceLabel(block.source)}
                      />
                    ))}
                  </div>
                )}
              </section>
            )}

            {result.images.length > 0 && (
              <section className="card overflow-hidden">
                <button
                  type="button"
                  onClick={() => toggleSection(`img-${idx}`)}
                  className="w-full px-5 sm:px-6 py-4 flex items-center justify-between text-left hover:bg-brand-surfaceMuted/50 transition-colors"
                >
                  <span className="font-semibold text-sm">
                    Kept images ({result.images.length})
                  </span>
                  <ChevronDownIcon
                    width={17}
                    height={17}
                    className={`text-brand-muted transition-transform ${imagesOpen ? 'rotate-180' : ''}`}
                  />
                </button>
                {imagesOpen && (
                  <div className="px-5 sm:px-6 pb-6 border-t border-brand-border pt-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
                    {result.images.map((img, iIdx) => {
                      const mime = img.image_format === 'jpg' ? 'jpeg' : img.image_format || 'png';
                      return (
                        <div
                          key={`${img.source}-${img.order}-${iIdx}`}
                          className="rounded-xl border border-brand-border bg-brand-surfaceMuted overflow-hidden flex flex-col"
                        >
                          {img.resolved && img.data_base64 ? (
                            <div className="aspect-video bg-brand-bg flex items-center justify-center p-2 overflow-hidden">
                              <img
                                src={`data:image/${mime};base64,${img.data_base64}`}
                                alt={`Image from ${formatSourceLabel(img.source)}`}
                                className="max-h-full max-w-full object-contain rounded"
                              />
                            </div>
                          ) : (
                            <div className="aspect-video bg-brand-bg flex items-center justify-center p-4 text-center text-xs text-brand-muted">
                              Image link not found
                            </div>
                          )}
                          <div className="px-3.5 py-2.5 text-xs flex items-center justify-between gap-2 border-t border-brand-border">
                            <span className="font-medium text-brand-text truncate">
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
              </section>
            )}
          </div>
        );
      })}
    </div>
  );
}
