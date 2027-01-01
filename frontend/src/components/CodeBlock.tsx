import { useMemo, useState } from 'react';
import { CheckIcon, CopyIcon } from './Icons';

interface CodeBlockProps {
  code: string;
  language?: string | null;
  source?: string;
}

const KEYWORDS =
  /\b(def|class|return|import|from|async|await|if|elif|else|for|while|in|try|except|finally|with|as|pass|break|continue|lambda|yield|raise|True|False|None|const|let|var|function|export|default|new|typeof|interface|type|SELECT|FROM|WHERE|JOIN|GROUP BY|ORDER BY|INSERT|INTO|UPDATE|DELETE|CREATE|TABLE|fn|pub|struct|impl|func|package|int|str|float|bool|dict|list)\b/g;

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function highlightCode(raw: string): string {
  const escaped = escapeHtml(raw);
  // Single-pass token regex so earlier spans are never double-highlighted.
  const tokenRe =
    /(#[^\n]*|\/\/[^\n]*|--[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`[^`]*`|\b\d+(?:\.\d+)?\b|\b(?:def|class|return|import|from|async|await|if|elif|else|for|while|in|try|except|finally|with|as|pass|break|continue|lambda|yield|raise|True|False|None|const|let|var|function|export|default|new|typeof|interface|type|SELECT|FROM|WHERE|JOIN|INSERT|INTO|UPDATE|DELETE|CREATE|TABLE|fn|pub|struct|impl|func|package|int|str|float|bool|dict|list)\b)/g;
  KEYWORDS.lastIndex = 0;
  return escaped.replace(tokenRe, (match) => {
    if (match.startsWith('#') || match.startsWith('//') || match.startsWith('--')) {
      return `<span class="tok-com">${match}</span>`;
    }
    if (match.startsWith('"') || match.startsWith("'") || match.startsWith('`')) {
      return `<span class="tok-str">${match}</span>`;
    }
    if (/^\d/.test(match)) {
      return `<span class="tok-num">${match}</span>`;
    }
    return `<span class="tok-kw">${match}</span>`;
  });
}

export function CodeBlock({ code, language, source }: CodeBlockProps) {
  const [copied, setCopied] = useState(false);
  const highlighted = useMemo(() => highlightCode(code), [code]);

  const handleCopy = async () => {
    await navigator.clipboard.writeText(code);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div className="rounded-xl border border-brand-border bg-brand-surfaceMuted overflow-hidden">
      <div className="flex items-center justify-between px-3.5 py-2 border-b border-brand-border text-xs">
        <div className="flex items-center gap-2">
          <span className="font-mono font-medium text-brand-accent">
            {language || 'code'}
          </span>
          {source && <span className="text-brand-muted">{source}</span>}
        </div>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1 text-brand-muted hover:text-brand-text transition-colors"
        >
          {copied ? <CheckIcon width={14} height={14} /> : <CopyIcon width={14} height={14} />}
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre className="p-4 text-xs sm:text-sm font-mono overflow-x-auto leading-relaxed text-brand-text">
        <code dangerouslySetInnerHTML={{ __html: highlighted }} />
      </pre>
    </div>
  );
}
