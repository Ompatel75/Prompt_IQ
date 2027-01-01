import { compressFile } from '../api/files';
import type { ExtractedCodeBlockInfo, ExtractedImageInfo } from '../types/api';

const DOC_EXTENSIONS = ['pdf', 'pptx', 'md', 'markdown'];
const TEXT_EXTENSIONS = [
  'txt',
  'csv',
  'json',
  'xml',
  'yaml',
  'yml',
  'log',
  'py',
  'js',
  'ts',
  'tsx',
  'jsx',
  'html',
  'css',
  'sql',
  'java',
  'cpp',
  'c',
  'go',
  'rs',
];

export const MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024;
export const ACCEPT_ATTRIBUTE = [
  ...DOC_EXTENSIONS.map((ext) => `.${ext}`),
  ...TEXT_EXTENSIONS.map((ext) => `.${ext}`),
].join(',');

export function getExtension(filename: string): string {
  const parts = filename.toLowerCase().split('.');
  return parts.length > 1 ? parts[parts.length - 1] : '';
}

export function isSupportedAttachment(file: File): boolean {
  const ext = getExtension(file.name);
  return DOC_EXTENSIONS.includes(ext) || TEXT_EXTENSIONS.includes(ext);
}

export function isDocumentAttachment(file: File): boolean {
  return DOC_EXTENSIONS.includes(getExtension(file.name));
}

export function getFileTypeLabel(filename: string): string {
  const ext = getExtension(filename);
  if (ext === 'pdf') return 'PDF';
  if (ext === 'pptx') return 'Slides';
  if (ext === 'md' || ext === 'markdown') return 'Markdown';
  if (ext === 'csv') return 'Table';
  if (['py', 'js', 'ts', 'tsx', 'jsx', 'html', 'css', 'sql', 'java', 'cpp', 'c', 'go', 'rs'].includes(ext)) {
    return 'Code';
  }
  return 'Text';
}

export function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatSourceLabel(source?: string | null): string {
  if (!source) return '';
  const pageMatch = source.match(/^page[_\s-]*(\d+)$/i);
  if (pageMatch) return `Page ${pageMatch[1]}`;
  const slideMatch = source.match(/^slide[_\s-]*(\d+)$/i);
  if (slideMatch) return `Slide ${slideMatch[1]}`;
  if (/^markdown$/i.test(source) || /^md$/i.test(source)) return 'Document';
  return source.replace(/[_-]+/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
}

export function countWords(text: string): number {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  return trimmed.split(/\s+/).length;
}

export function validateIncomingFiles(
  incoming: File[],
  existing: File[],
): { accepted: File[]; error: string | null } {
  const accepted: File[] = [];
  const rejected: string[] = [];
  const existingKeys = new Set(existing.map((f) => `${f.name}::${f.size}::${f.lastModified}`));

  for (const file of incoming) {
    const key = `${file.name}::${file.size}::${file.lastModified}`;
    if (existingKeys.has(key)) continue;
    if (!isSupportedAttachment(file)) {
      rejected.push(`"${file.name}" isn't a supported file type.`);
      continue;
    }
    if (file.size === 0) {
      rejected.push(`"${file.name}" is empty.`);
      continue;
    }
    if (file.size > MAX_ATTACHMENT_BYTES) {
      rejected.push(`"${file.name}" is larger than 25 MB.`);
      continue;
    }
    existingKeys.add(key);
    accepted.push(file);
  }

  return {
    accepted,
    error: rejected.length > 0 ? rejected[0] : null,
  };
}

export interface ProcessedAttachmentsResult {
  sections: string[];
  codeBlocks: ExtractedCodeBlockInfo[];
  images: ExtractedImageInfo[];
  docOriginalSize: number;
  docShortenedSize: number;
  docSaved: number;
  fileNames: string[];
  fileTextSections: number;
  tableSections: number;
}

export async function processAttachments(
  files: File[],
  ratio: number,
): Promise<ProcessedAttachmentsResult> {
  const sections: string[] = [];
  const codeBlocks: ExtractedCodeBlockInfo[] = [];
  const images: ExtractedImageInfo[] = [];
  let docOriginalSize = 0;
  let docShortenedSize = 0;
  let docSaved = 0;
  let fileTextSections = 0;
  let tableSections = 0;

  for (const file of files) {
    if (isDocumentAttachment(file)) {
      const res = await compressFile(file, ratio);
      if (res.compressed_text.trim()) {
        sections.push(`[Attached file: ${res.filename}]\n${res.compressed_text.trim()}`);
      }
      codeBlocks.push(...res.code_blocks);
      images.push(...res.images);
      docOriginalSize += res.original_tokens;
      docShortenedSize += res.compressed_tokens;
      docSaved += res.tokens_saved;
      fileTextSections += res.text_segments;
      tableSections += res.untouched_table_segments;
    } else {
      const text = (await file.text()).trim();
      if (text) {
        sections.push(`[Attached file: ${file.name}]\n${text}`);
      }
    }
  }

  return {
    sections,
    codeBlocks,
    images,
    docOriginalSize,
    docShortenedSize,
    docSaved,
    fileNames: files.map((f) => f.name),
    fileTextSections,
    tableSections,
  };
}
