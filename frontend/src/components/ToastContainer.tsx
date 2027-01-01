import { useToastStore } from '../store/toastStore';
import { CloseIcon } from './Icons';

export function ToastContainer() {
  const { toasts, dismiss } = useToastStore();

  if (toasts.length === 0) return null;

  return (
    <div
      className="fixed bottom-5 right-5 z-50 flex flex-col gap-2.5 w-full max-w-sm px-4 sm:px-0 pointer-events-none"
      aria-live="polite"
    >
      {toasts.map((item) => {
        const styles =
          item.kind === 'success'
            ? 'bg-brand-surface border-brand-success/40 text-brand-text'
            : item.kind === 'error'
              ? 'bg-brand-surface border-brand-danger/40 text-brand-text'
              : 'bg-brand-surface border-brand-border text-brand-text';
        const dot =
          item.kind === 'success'
            ? 'bg-brand-success'
            : item.kind === 'error'
              ? 'bg-brand-danger'
              : 'bg-brand-accent';

        return (
          <div
            key={item.id}
            className={`pointer-events-auto flex items-start gap-3 rounded-xl border px-4 py-3 shadow-soft text-sm ${styles}`}
          >
            <span className={`mt-1.5 h-2 w-2 shrink-0 rounded-full ${dot}`} />
            <p className="flex-1 leading-snug break-words">{item.message}</p>
            <button
              type="button"
              onClick={() => dismiss(item.id)}
              className="text-brand-muted hover:text-brand-text transition-colors"
              aria-label="Dismiss notification"
            >
              <CloseIcon width={15} height={15} />
            </button>
          </div>
        );
      })}
    </div>
  );
}
