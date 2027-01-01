import { CloseIcon, FileIcon } from './Icons';
import { formatFileSize, getFileTypeLabel } from '../utils/attachments';

interface AttachmentListProps {
  files: File[];
  onRemove?: (index: number) => void;
  disabled?: boolean;
}

export function AttachmentList({ files, onRemove, disabled }: AttachmentListProps) {
  if (files.length === 0) return null;

  return (
    <div className="flex flex-wrap gap-2">
      {files.map((file, index) => (
        <div
          key={`${file.name}-${file.size}-${file.lastModified}`}
          className="inline-flex items-center gap-2 rounded-xl border border-brand-border bg-brand-surfaceMuted px-2.5 py-1.5 max-w-[240px]"
        >
          <span className="h-7 w-7 shrink-0 rounded-lg bg-brand-accentSoft text-brand-accent flex items-center justify-center">
            <FileIcon width={14} height={14} />
          </span>
          <div className="min-w-0 flex-1">
            <div className="text-xs font-medium text-brand-text truncate">{file.name}</div>
            <div className="text-[10px] text-brand-muted">
              {getFileTypeLabel(file.name)} · {formatFileSize(file.size)}
            </div>
          </div>
          {onRemove && (
            <button
              type="button"
              disabled={disabled}
              onClick={() => onRemove(index)}
              className="p-0.5 rounded-md text-brand-muted hover:text-brand-text hover:bg-brand-border/60 transition-colors disabled:opacity-40"
              aria-label={`Remove ${file.name}`}
            >
              <CloseIcon width={13} height={13} />
            </button>
          )}
        </div>
      ))}
    </div>
  );
}
