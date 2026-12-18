import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  Download,
  FileAudio,
  Loader2,
  UploadCloud,
  X,
  XCircle,
  Info,
} from 'lucide-react';
import { fileUrl } from '../api';

export function cls(...parts: (string | false | null | undefined)[]): string {
  return parts.filter(Boolean).join(' ');
}

export function formatBytes(n?: number | null): string {
  if (n === undefined || n === null) return '—';
  if (n < 1024) return `${n} o`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} Ko`;
  if (n < 1024 * 1024 * 1024) return `${(n / 1024 / 1024).toFixed(1)} Mo`;
  return `${(n / 1024 / 1024 / 1024).toFixed(2)} Go`;
}

export function formatDuration(sec?: number | null): string {
  if (sec === undefined || sec === null || !isFinite(sec)) return '—';
  if (sec < 60) return `${sec.toFixed(1)} s`;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  if (m < 60) return `${m} min ${s.toString().padStart(2, '0')} s`;
  const h = Math.floor(m / 60);
  return `${h} h ${(m % 60).toString().padStart(2, '0')} min`;
}

export function formatTimeAgo(ts?: number | null): string {
  if (!ts) return '—';
  const diff = Math.max(0, Date.now() / 1000 - ts);
  if (diff < 60) return `il y a ${Math.floor(diff)} s`;
  if (diff < 3600) return `il y a ${Math.floor(diff / 60)} min`;
  if (diff < 86400) return `il y a ${Math.floor(diff / 3600)} h`;
  return new Date(ts * 1000).toLocaleDateString();
}

export function formatHz(hz?: number | null): string {
  if (!hz) return '—';
  return `${(hz / 1000).toFixed(hz % 1000 === 0 ? 0 : 1)} kHz`;
}

/* ------------------------------------------------------------------ toasts */
type ToastKind = 'success' | 'error' | 'info';
interface ToastItem {
  id: number;
  kind: ToastKind;
  message: string;
}
interface ToastCtx {
  push: (kind: ToastKind, message: string) => void;
  success: (message: string) => void;
  error: (message: string) => void;
  info: (message: string) => void;
}
const ToastContext = createContext<ToastCtx>({
  push: () => {},
  success: () => {},
  error: () => {},
  info: () => {},
});

export function ToastProvider({ children }: { children: React.ReactNode }) {
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const counter = useRef(1);
  const push = useCallback((kind: ToastKind, message: string) => {
    const id = counter.current++;
    setToasts((prev) => [...prev.slice(-4), { id, kind, message }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, kind === 'error' ? 7000 : 4200);
  }, []);
  const value = useMemo<ToastCtx>(
    () => ({
      push,
      success: (m) => push('success', m),
      error: (m) => push('error', m),
      info: (m) => push('info', m),
    }),
    [push],
  );
  return (
    <ToastContext.Provider value={value}>
      {children}
      <div className="toasts">
        {toasts.map((t) => (
          <div key={t.id} className={cls('toast', `toast-${t.kind}`)}>
            {t.kind === 'success' ? <CheckCircle2 size={18} /> : t.kind === 'error' ? <XCircle size={18} /> : <Info size={18} />}
            <span>{t.message}</span>
            <button className="toast-close" onClick={() => setToasts((p) => p.filter((x) => x.id !== t.id))}>
              <X size={14} />
            </button>
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  );
}

export function useToast(): ToastCtx {
  return useContext(ToastContext);
}

/* ------------------------------------------------------------------ basics */
export function Card({
  title,
  subtitle,
  icon,
  actions,
  children,
  className,
  padded = true,
}: {
  title?: React.ReactNode;
  subtitle?: React.ReactNode;
  icon?: React.ReactNode;
  actions?: React.ReactNode;
  children?: React.ReactNode;
  className?: string;
  padded?: boolean;
}) {
  return (
    <section className={cls('card', className)}>
      {(title || actions) && (
        <header className="card-head">
          <div className="card-head-left">
            {icon && <span className="card-icon">{icon}</span>}
            <div>
              {title && <h3 className="card-title">{title}</h3>}
              {subtitle && <p className="card-subtitle">{subtitle}</p>}
            </div>
          </div>
          {actions && <div className="card-actions">{actions}</div>}
        </header>
      )}
      <div className={padded ? 'card-body' : ''}>{children}</div>
    </section>
  );
}

type BtnVariant = 'primary' | 'secondary' | 'ghost' | 'danger' | 'soft';
export function Button({
  children,
  variant = 'secondary',
  size = 'md',
  icon,
  loading = false,
  className,
  ...rest
}: React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: BtnVariant;
  size?: 'sm' | 'md' | 'lg';
  icon?: React.ReactNode;
  loading?: boolean;
}) {
  return (
    <button className={cls('btn', `btn-${variant}`, `btn-${size}`, className)} disabled={rest.disabled || loading} {...rest}>
      {loading ? <Loader2 size={16} className="spin" /> : icon}
      {children}
    </button>
  );
}

export function IconButton({
  children,
  title,
  className,
  ...rest
}: React.ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button title={title} className={cls('icon-btn', className)} {...rest}>
      {children}
    </button>
  );
}

export function Badge({
  children,
  tone = 'neutral',
  dot = false,
}: {
  children: React.ReactNode;
  tone?: 'neutral' | 'success' | 'warn' | 'danger' | 'info' | 'violet';
  dot?: boolean;
}) {
  return (
    <span className={cls('badge', `badge-${tone}`)}>
      {dot && <span className="badge-dot" />}
      {children}
    </span>
  );
}

export function Field({
  label,
  hint,
  children,
  className,
  right,
}: {
  label?: React.ReactNode;
  hint?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
  right?: React.ReactNode;
}) {
  return (
    <label className={cls('field', className)}>
      {(label || right) && (
        <span className="field-head">
          {label && <span className="field-label">{label}</span>}
          {right}
        </span>
      )}
      {children}
      {hint && <span className="field-hint">{hint}</span>}
    </label>
  );
}

export function Slider({
  label,
  value,
  min,
  max,
  step = 0.01,
  onChange,
  format,
  hint,
  disabled,
}: {
  label: React.ReactNode;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (v: number) => void;
  format?: (v: number) => string;
  hint?: string;
  disabled?: boolean;
}) {
  const pct = Math.max(0, Math.min(100, ((value - min) / (max - min || 1)) * 100));
  return (
    <div className={cls('slider-field', disabled && 'is-disabled')}>
      <div className="slider-head">
        <span className="field-label">{label}</span>
        <span className="slider-value">{format ? format(value) : value}</span>
      </div>
      <input
        type="range"
        className="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        style={{ ['--pct' as any]: `${pct}%` }}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
      {hint && <span className="field-hint">{hint}</span>}
    </div>
  );
}

export function Toggle({
  checked,
  onChange,
  label,
  hint,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  label: React.ReactNode;
  hint?: string;
}) {
  return (
    <label className="toggle-row">
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        className={cls('toggle', checked && 'is-on')}
        onClick={() => onChange(!checked)}
      >
        <span className="toggle-thumb" />
      </button>
      <span>
        <span className="field-label">{label}</span>
        {hint && <span className="field-hint block">{hint}</span>}
      </span>
    </label>
  );
}

export function Spinner({ label }: { label?: string }) {
  return (
    <div className="spinner-row">
      <Loader2 size={18} className="spin" />
      {label && <span>{label}</span>}
    </div>
  );
}

export function ProgressBar({ value, label, tone = 'accent' }: { value: number; label?: React.ReactNode; tone?: 'accent' | 'warn' | 'danger' | 'success' }) {
  const pct = Math.max(0, Math.min(100, value * 100));
  return (
    <div className="progress-wrap">
      {label && <div className="progress-label">{label}</div>}
      <div className={cls('progress', `progress-${tone}`)}>
        <div className="progress-fill" style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

export function EmptyState({
  icon,
  title,
  description,
  action,
}: {
  icon?: React.ReactNode;
  title: string;
  description?: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="empty-state">
      {icon && <div className="empty-icon">{icon}</div>}
      <h3>{title}</h3>
      {description && <p>{description}</p>}
      {action && <div className="empty-action">{action}</div>}
    </div>
  );
}

export function Tabs({
  tabs,
  value,
  onChange,
}: {
  tabs: { id: string; label: React.ReactNode; icon?: React.ReactNode }[];
  value: string;
  onChange: (id: string) => void;
}) {
  return (
    <div className="tabs" role="tablist">
      {tabs.map((t) => (
        <button
          key={t.id}
          role="tab"
          aria-selected={value === t.id}
          className={cls('tab', value === t.id && 'is-active')}
          onClick={() => onChange(t.id)}
        >
          {t.icon}
          {t.label}
        </button>
      ))}
    </div>
  );
}

export function Modal({
  open,
  onClose,
  title,
  children,
  footer,
  wide,
}: {
  open: boolean;
  onClose: () => void;
  title: React.ReactNode;
  children: React.ReactNode;
  footer?: React.ReactNode;
  wide?: boolean;
}) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);
  if (!open) return null;
  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className={cls('modal', wide && 'modal-wide')} role="dialog" aria-modal="true">
        <header className="modal-head">
          <h3>{title}</h3>
          <IconButton onClick={onClose} title="Fermer">
            <X size={18} />
          </IconButton>
        </header>
        <div className="modal-body">{children}</div>
        {footer && <footer className="modal-foot">{footer}</footer>}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------- file dropzone */
export function FileDrop({
  onFiles,
  multiple = false,
  accept,
  label,
  hint,
  files,
  icon,
  disabled,
}: {
  onFiles: (files: File[]) => void;
  multiple?: boolean;
  accept?: string;
  label?: string;
  hint?: string;
  files?: File[];
  icon?: React.ReactNode;
  disabled?: boolean;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const handle = (list: FileList | null) => {
    if (!list || disabled) return;
    const arr = Array.from(list);
    if (arr.length) onFiles(multiple ? arr : [arr[0]]);
  };

  return (
    <div
      className={cls('dropzone', dragging && 'is-dragging', disabled && 'is-disabled')}
      onClick={() => !disabled && inputRef.current?.click()}
      onDragOver={(e) => {
        e.preventDefault();
        if (!disabled) setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        handle(e.dataTransfer.files);
      }}
    >
      <input
        ref={inputRef}
        type="file"
        hidden
        multiple={multiple}
        accept={accept}
        onChange={(e) => {
          handle(e.target.files);
          e.target.value = '';
        }}
      />
      <div className="dropzone-icon">{icon || <UploadCloud size={26} />}</div>
      <div className="dropzone-text">
        <strong>{label || 'Déposez un fichier audio ici'}</strong>
        <span>{hint || 'ou cliquez pour parcourir · WAV, MP3, FLAC, OGG, M4A, OPUS…'}</span>
      </div>
      {files && files.length > 0 && (
        <div className="dropzone-files">
          {files.slice(0, 8).map((f, i) => (
            <span className="file-chip" key={`${f.name}-${i}`}>
              <FileAudio size={13} />
              {f.name}
              <em>{formatBytes(f.size)}</em>
            </span>
          ))}
          {files.length > 8 && <span className="file-chip">+{files.length - 8} autres</span>}
        </div>
      )}
    </div>
  );
}

/* ---------------------------------------------------------------- audio player */
export function AudioPlayer({
  src,
  filename,
  subtitle,
  compact,
}: {
  src: string;
  filename?: string;
  subtitle?: React.ReactNode;
  compact?: boolean;
}) {
  if (!src) return null;
  return (
    <div className={cls('audio-result', compact && 'audio-compact')}>
      <div className="audio-result-head">
        <div className="audio-result-title">
          <span className="audio-icon">
            <FileAudio size={18} />
          </span>
          <div>
            <strong>{filename || 'Résultat audio'}</strong>
            {subtitle && <span>{subtitle}</span>}
          </div>
        </div>
        <a className="btn btn-soft btn-sm" href={fileUrl(src)} download={filename} target="_blank" rel="noreferrer">
          <Download size={15} /> Télécharger
        </a>
      </div>
      <audio controls preload="metadata" src={fileUrl(src)} />
    </div>
  );
}

/* ------------------------------------------------------------------- accordion */
export function Collapse({
  title,
  children,
  defaultOpen = false,
  icon,
}: {
  title: React.ReactNode;
  children: React.ReactNode;
  defaultOpen?: boolean;
  icon?: React.ReactNode;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className={cls('collapse', open && 'is-open')}>
      <button type="button" className="collapse-head" onClick={() => setOpen(!open)}>
        <span className="collapse-title">
          {icon}
          {title}
        </span>
        <ChevronDown size={16} className="collapse-arrow" />
      </button>
      {open && <div className="collapse-body">{children}</div>}
    </div>
  );
}

/* ------------------------------------------------------------------ warnings */
export function Notice({
  tone = 'info',
  children,
  style,
}: {
  tone?: 'info' | 'warn' | 'danger' | 'success';
  children: React.ReactNode;
  style?: React.CSSProperties;
}) {
  return (
    <div className={cls('notice', `notice-${tone}`)} style={style}>
      {tone === 'warn' || tone === 'danger' ? <AlertCircle size={17} /> : <Info size={17} />}
      <div>{children}</div>
    </div>
  );
}

/* -------------------------------------------------------------- log viewer */
export function LogView({ lines, maxHeight = 280 }: { lines: string[]; maxHeight?: number }) {
  const boxRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (boxRef.current) boxRef.current.scrollTop = boxRef.current.scrollHeight;
  }, [lines.length]);
  return (
    <div className="log-view" ref={boxRef} style={{ maxHeight }}>
      {lines.length === 0 ? <span className="muted">Aucun journal pour le moment.</span> : lines.map((l, i) => <div key={i}>{l}</div>)}
    </div>
  );
}
