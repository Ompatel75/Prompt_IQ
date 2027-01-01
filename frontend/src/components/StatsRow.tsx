interface StatItem {
  label: string;
  value: string | number;
  highlight?: 'success' | 'accent';
}

export function StatsRow({ items }: { items: StatItem[] }) {
  return (
    <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
      {items.map((item) => {
        const valueColor =
          item.highlight === 'success'
            ? 'text-brand-success'
            : item.highlight === 'accent'
              ? 'text-brand-accent'
              : 'text-brand-text';
        const bgClass =
          item.highlight === 'success'
            ? 'bg-brand-successSoft border-brand-success/20'
            : 'bg-brand-surfaceMuted border-brand-border';
        return (
          <div
            key={item.label}
            className={`rounded-xl border px-3.5 py-2.5 ${bgClass}`}
          >
            <div className="text-[11px] font-medium uppercase tracking-wide text-brand-muted">
              {item.label}
            </div>
            <div className={`mt-1 text-lg font-semibold tabular-nums ${valueColor}`}>
              {item.value}
            </div>
          </div>
        );
      })}
    </div>
  );
}
