import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  AudioLines,
  Boxes,
  CircleStop,
  CloudDownload,
  Combine,
  Database,
  Download,
  ExternalLink,
  FileBox,
  FolderInput,
  Heart,
  Info,
  Layers,
  Link2,
  Pencil,
  Plus,
  RefreshCw,
  Search,
  Sparkles,
  Star,
  Trash2,
  Upload,
  Wand2,
  X,
} from 'lucide-react';
import {
  apiDelete,
  apiGet,
  apiPatch,
  apiPost,
  apiPostForm,
  cancelJob,
  errorMessage,
  isJobActive,
  Job,
  watchJob,
} from '../api';
import {
  Badge,
  Button,
  Card,
  Collapse,
  EmptyState,
  Field,
  FileDrop,
  IconButton,
  LogView,
  Modal,
  Notice,
  ProgressBar,
  Slider,
  Spinner,
  Tabs,
  cls,
  formatBytes,
  formatTimeAgo,
  useToast,
} from '../components/ui';

const EMOJIS = ['🎤', '🎙️', '👩', '👨', '🧑', '🧚', '🤖', '👾', '🐱', '🦊', '🌟', '🔥', '💎', '🎧', '🎵', '🌙', '⚡', '💜'];
const COLORS: { id: string; label: string; c1: string; c2: string; glow: string; swatch: string }[] = [
  { id: 'teal', label: 'Turquoise', c1: 'rgba(45,212,191,0.45)', c2: 'rgba(56,189,248,0.16)', glow: 'rgba(45,212,191,0.75)', swatch: 'linear-gradient(135deg,#5eead4,#38bdf8)' },
  { id: 'violet', label: 'Violet', c1: 'rgba(167,139,250,0.46)', c2: 'rgba(244,114,182,0.16)', glow: 'rgba(167,139,250,0.75)', swatch: 'linear-gradient(135deg,#c4b5fd,#f472b6)' },
  { id: 'pink', label: 'Rose', c1: 'rgba(244,114,182,0.46)', c2: 'rgba(251,191,36,0.15)', glow: 'rgba(244,114,182,0.75)', swatch: 'linear-gradient(135deg,#f9a8d4,#fbbf24)' },
  { id: 'amber', label: 'Ambre', c1: 'rgba(251,191,36,0.46)', c2: 'rgba(251,113,133,0.15)', glow: 'rgba(251,191,36,0.75)', swatch: 'linear-gradient(135deg,#fde68a,#fb7185)' },
  { id: 'sky', label: 'Ciel', c1: 'rgba(56,189,248,0.46)', c2: 'rgba(45,212,191,0.15)', glow: 'rgba(56,189,248,0.75)', swatch: 'linear-gradient(135deg,#7dd3fc,#2dd4bf)' },
  { id: 'lime', label: 'Menthe', c1: 'rgba(163,230,53,0.4)', c2: 'rgba(45,212,191,0.14)', glow: 'rgba(163,230,53,0.65)', swatch: 'linear-gradient(135deg,#bef264,#2dd4bf)' },
];
const colorDef = (id?: string) => COLORS.find((c) => c.id === id) || COLORS[0];

function ModelAvatar({ model, small }: { model: any; small?: boolean }) {
  const c = colorDef(model.color);
  const style: React.CSSProperties = {
    ['--ma-1' as any]: c.c1,
    ['--ma-2' as any]: c.c2,
    ['--ma-glow' as any]: c.glow,
  };
  return (
    <div className={cls('model-avatar', small && 'is-small')} style={style}>
      {model.icon ? <span>{model.icon}</span> : model.kind === 'onnx' ? <Layers size={small ? 17 : 24} /> : <AudioLines size={small ? 17 : 24} />}
    </div>
  );
}

interface JobState { job: Job; title: string; onDone?: () => void }

export default function Models() {
  const toast = useToast();
  const navigate = useNavigate();
  const [tab, setTab] = useState('local');
  const [models, setModels] = useState<any[]>([]);
  const [stats, setStats] = useState<any>({});
  const [indices, setIndices] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [search, setSearch] = useState('');
  const [filter, setFilter] = useState<'all' | 'pth' | 'onnx' | 'fav'>('all');
  const [jobState, setJobState] = useState<JobState | null>(null);
  const [showJobLogs, setShowJobLogs] = useState(false);

  const [editModel, setEditModel] = useState<any | null>(null);
  const [editForm, setEditForm] = useState<any>({});
  const [savingEdit, setSavingEdit] = useState(false);
  const [deleteTarget, setDeleteTarget] = useState<any | null>(null);
  const [mergeOpen, setMergeOpen] = useState(false);
  const [mergeForm, setMergeForm] = useState<any>({ model_a: '', model_b: '', alpha: 0.5, filename: '', info: '' });
  const [extractSource, setExtractSource] = useState<any | null>(null);
  const [extractForm, setExtractForm] = useState<any>({ filename: '', sr: 0, f0: 'auto', version: 'auto', info: '' });
  const [folderOpen, setFolderOpen] = useState(false);
  const [folderPath, setFolderPath] = useState('');
  const [busyImport, setBusyImport] = useState(false);
  const [pendingBulk, setPendingBulk] = useState<File[]>([]);
  const [bulkOpen, setBulkOpen] = useState(false);
  const [indexUploading, setIndexUploading] = useState(false);

  const [catalog, setCatalog] = useState<any[]>([]);
  const [catalogLoading, setCatalogLoading] = useState(false);
  const [catalogError, setCatalogError] = useState('');
  const [catalogFilter, setCatalogFilter] = useState('all');
  const [catalogQuery, setCatalogQuery] = useState('');
  const [hfUrl, setHfUrl] = useState('');
  const [hfInspecting, setHfInspecting] = useState(false);
  const [hfResult, setHfResult] = useState<any | null>(null);
  const [hfError, setHfError] = useState('');
  const [hfSelected, setHfSelected] = useState<Record<string, boolean>>({});

  const bulkRef = useRef<HTMLInputElement | null>(null);
  const indexRef = useRef<HTMLInputElement | null>(null);
  const abortRef = useRef<{ aborted: boolean } | null>(null);

  const refresh = useCallback(async (silent = false) => {
    if (silent) setRefreshing(true);
    else setLoading(true);
    try {
      const [m, ix] = await Promise.all([apiGet('/api/models'), apiGet('/api/indices')]);
      setModels(m.models || []);
      setStats(m.stats || {});
      setIndices(ix.indices || []);
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, [toast]);

  useEffect(() => {
    refresh();
    return () => {
      if (abortRef.current) abortRef.current.aborted = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const loadCatalog = async (force = false) => {
    setCatalogLoading(true);
    setCatalogError('');
    try {
      const res = await apiGet(`/api/catalog/remote${force ? '?refresh=true' : ''}`);
      setCatalog(res.models || []);
    } catch (err) {
      setCatalogError(errorMessage(err));
    } finally {
      setCatalogLoading(false);
    }
  };

  useEffect(() => {
    if (tab === 'catalog' && catalog.length === 0 && !catalogLoading && !catalogError) loadCatalog();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tab]);

  const trackJob = useCallback(async (res: any, title: string, onDone?: () => void) => {
    if (!res?.job) return;
    const controller = { aborted: false };
    abortRef.current = controller;
    setJobState({ job: res.job, title, onDone });
    setShowJobLogs(false);
    try {
      const final = await watchJob(res.job.id, (j) => setJobState((prev) => (prev ? { ...prev, job: j } : prev)), { interval: 800, logs: 300, signal: controller });
      if (controller.aborted) return;
      setJobState((prev) => (prev ? { ...prev, job: final } : prev));
      if (final.status === 'completed') toast.success(`${title} : terminé`);
      else if (final.status === 'failed') toast.error(final.error || 'La tâche a échoué');
      onDone?.();
    } catch (err) {
      toast.error(errorMessage(err));
    }
  }, [toast]);

  const cancelActive = async () => {
    if (!jobState) return;
    try {
      await cancelJob(jobState.job.id);
      toast.info('Annulation demandée');
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const jobActive = jobState ? isJobActive(jobState.job) : false;

  /* ------------------------------------------------------------ library */
  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return models.filter((m) => {
      if (filter === 'pth' && m.kind !== 'pth') return false;
      if (filter === 'onnx' && m.kind !== 'onnx') return false;
      if (filter === 'fav' && !m.favorite) return false;
      if (!q) return true;
      return [m.display_name, m.filename, m.info, m.version, m.tags?.join(' ')].filter(Boolean).join(' ').toLowerCase().includes(q);
    });
  }, [models, filter, search]);

  const runBulkImport = async () => {
    if (pendingBulk.length === 0) return;
    setBusyImport(true);
    try {
      const form = new FormData();
      for (const f of pendingBulk) form.append('files', f);
      const res = await apiPostForm('/api/models/bulk-import', form);
      if (res.errors?.length) toast.error(`${res.errors.length} fichier(s) ignoré(s) : ${res.errors[0].filename} — ${res.errors[0].error}`);
      if (res.count > 0) toast.success(`${res.count} élément(s) importé(s) dans la bibliothèque`);
      setPendingBulk([]);
      setBulkOpen(false);
      setTab('local');
      await refresh(true);
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setBusyImport(false);
    }
  };

  const runFolderImport = async () => {
    if (!folderPath.trim()) return toast.info('Indiquez le chemin du dossier');
    setBusyImport(true);
    try {
      const res = await apiPost('/api/models/import-folder', { folder: folderPath.trim(), recursive: true });
      if (res.errors?.length) toast.error(`${res.errors.length} fichier(s) ignoré(s) : ${res.errors[0].error}`);
      if (res.count > 0) toast.success(`${res.count} fichier(s) importé(s) depuis le dossier`);
      else if (!res.errors?.length) toast.info('Aucun fichier .pth, .onnx, .index ou .zip trouvé dans ce dossier');
      setFolderPath('');
      setFolderOpen(false);
      await refresh(true);
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setBusyImport(false);
    }
  };

  const toggleFavorite = async (m: any) => {
    try {
      await apiPatch(`/api/models/${encodeURIComponent(m.id)}`, { favorite: !m.favorite });
      await refresh(true);
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const openEdit = (m: any) => {
    setEditModel(m);
    setEditForm({
      display_name: m.display_name || '',
      icon: m.icon || '',
      color: m.color || 'teal',
      info: m.info || '',
      index_path: m.index_path ? String(m.index_path).split(/[\\/]/).pop() : '',
      tags: (m.tags || []).join(', '),
      notes: m.notes || '',
      favorite: !!m.favorite,
    });
  };

  const saveEdit = async () => {
    if (!editModel) return;
    setSavingEdit(true);
    try {
      const payload: any = {
        display_name: editForm.display_name,
        icon: editForm.icon,
        color: editForm.color,
        tags: editForm.tags,
        notes: editForm.notes,
        favorite: editForm.favorite,
        index_path: editForm.index_path || null,
      };
      if (editModel.kind === 'pth' && editForm.info !== editModel.info) payload.info = editForm.info;
      await apiPatch(`/api/models/${encodeURIComponent(editModel.id)}`, payload);
      toast.success('Modèle mis à jour');
      setEditModel(null);
      await refresh(true);
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setSavingEdit(false);
    }
  };

  const confirmDelete = async () => {
    if (!deleteTarget) return;
    try {
      await apiDelete(`/api/models/${encodeURIComponent(deleteTarget.id)}`);
      toast.success(`Modèle supprimé : ${deleteTarget.filename}`);
      setDeleteTarget(null);
      await refresh(true);
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const startExport = async (m: any) => {
    try {
      const res = await apiPost(`/api/models/${encodeURIComponent(m.id)}/export-onnx`, { filename: m.filename.replace(/\.pth$/i, '.onnx') });
      trackJob(res, `Export ONNX · ${m.display_name}`, () => refresh(true));
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const openExtract = (m: any) => {
    setExtractSource(m);
    setExtractForm({ filename: m.filename.replace(/\.pth$/i, '_small.pth'), sr: 0, f0: 'auto', version: 'auto', info: '' });
  };

  const runExtract = async () => {
    if (!extractSource) return;
    try {
      const res = await apiPost('/api/models/extract', {
        source: extractSource.id,
        filename: extractForm.filename,
        sr: extractForm.sr || null,
        f0: extractForm.f0 === 'auto' ? null : extractForm.f0 === 'oui' ? 1 : 0,
        version: extractForm.version === 'auto' ? null : extractForm.version,
        info: extractForm.info || undefined,
        name: (extractForm.filename || 'modele').replace(/\.pth$/i, ''),
      });
      setExtractSource(null);
      trackJob(res, 'Extraction du modèle', () => refresh(true));
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const openMerge = () => {
    const pths = models.filter((m) => m.kind === 'pth');
    setMergeForm({ model_a: pths[0]?.id || '', model_b: pths[1]?.id || pths[0]?.id || '', alpha: 0.5, filename: '', info: '' });
    setMergeOpen(true);
  };

  const runMerge = async () => {
    if (!mergeForm.model_a || !mergeForm.model_b) return toast.info('Choisissez deux modèles');
    try {
      const a = mergeForm.model_a.replace(/\.pth$/i, '');
      const b = mergeForm.model_b.replace(/\.pth$/i, '');
      const res = await apiPost('/api/models/merge', {
        model_a: mergeForm.model_a,
        model_b: mergeForm.model_b,
        alpha: mergeForm.alpha,
        filename: mergeForm.filename || `fusion_${a}_${b}.pth`,
        info: mergeForm.info || undefined,
      });
      setMergeOpen(false);
      trackJob(res, 'Fusion des modèles', () => refresh(true));
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const onIndexUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setIndexUploading(true);
    try {
      const res = await apiPostForm('/api/indices/upload', (() => { const f = new FormData(); f.append('file', file); return f; })());
      toast.success(`Index ajouté : ${res.index.filename}`);
      await refresh(true);
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setIndexUploading(false);
    }
  };

  const deleteIndex = async (ix: any) => {
    if (!window.confirm(`Supprimer l’index ${ix.filename} ?`)) return;
    try {
      await apiDelete(`/api/indices/${encodeURIComponent(ix.filename)}`);
      toast.success('Index supprimé');
      await refresh(true);
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  /* ------------------------------------------------------------- remote */
  const categories = useMemo(() => Array.from(new Set(catalog.map((c) => c.category))).sort(), [catalog]);
  const filteredCatalog = useMemo(() => {
    const q = catalogQuery.trim().toLowerCase();
    return catalog.filter((c) => {
      if (catalogFilter !== 'all' && c.category !== catalogFilter) return false;
      if (!q) return true;
      return `${c.id} ${c.name} ${(c.files || []).map((f: any) => f.filename).join(' ')}`.toLowerCase().includes(q);
    });
  }, [catalog, catalogFilter, catalogQuery]);

  const downloadRemote = async (item: any) => {
    try {
      const res = await apiPost('/api/catalog/download', { id: item.id });
      trackJob(res, `Téléchargement · ${item.name}`, () => refresh(true));
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const inspectUrl = async () => {
    if (!hfUrl.trim()) return toast.info('Collez un lien Hugging Face');
    setHfInspecting(true);
    setHfError('');
    setHfResult(null);
    setHfSelected({});
    try {
      const res = await apiGet(`/api/catalog/inspect-url?url=${encodeURIComponent(hfUrl.trim())}`);
      setHfResult(res);
      const sel: Record<string, boolean> = {};
      for (const f of res.files || []) sel[f.path] = true;
      setHfSelected(sel);
      if (!res.count) setHfError('Aucun modèle de voix (.pth, .onnx, .index) trouvé dans ce lien.');
    } catch (err) {
      setHfError(errorMessage(err));
    } finally {
      setHfInspecting(false);
    }
  };

  const importFromUrl = async () => {
    if (!hfResult) return;
    const paths = Object.entries(hfSelected).filter(([, v]) => v).map(([k]) => k);
    if (paths.length === 0) return toast.info('Sélectionnez au moins un fichier');
    try {
      const res = await apiPost('/api/catalog/import-url', { url: hfResult.input || hfUrl.trim(), paths });
      trackJob(res, `Import Hugging Face · ${hfResult.repo}`, async () => {
        await refresh(true);
        setHfResult(null);
        setHfUrl('');
        setTab('local');
      });
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  if (loading) {
    return (
      <div className="page-stack">
        <Card><Spinner label="Chargement de la bibliothèque…" /></Card>
      </div>
    );
  }

  const pths = models.filter((m) => m.kind === 'pth');

  return (
    <div className="page-stack">
      <div className="toolbar">
        <Tabs
          tabs={[
            { id: 'local', label: 'Bibliothèque', icon: <Boxes size={15} /> },
            { id: 'indices', label: `Index FAISS (${indices.length})`, icon: <Database size={15} /> },
            { id: 'catalog', label: 'Hugging Face & catalogue', icon: <CloudDownload size={15} /> },
          ]}
          value={tab}
          onChange={setTab}
        />
        <div className="row-wrap">
          <Button variant="secondary" icon={<RefreshCw size={15} />} loading={refreshing} onClick={() => refresh(true)}>Actualiser</Button>
          {tab !== 'indices' && (
            <>
              <Button variant="soft" icon={<FolderInput size={15} />} disabled={jobActive} onClick={() => setFolderOpen(true)}>Dossier local</Button>
              <Button variant="primary" icon={<Upload size={15} />} disabled={jobActive} onClick={() => { setPendingBulk([]); setBulkOpen(true); }}>
                Importer
              </Button>
            </>
          )}
        </div>
      </div>

      {jobState && (
        <Card
          title={jobState.title}
          icon={<Wand2 size={17} />}
          actions={
            <div className="row" style={{ gap: 6 }}>
              {jobActive && <Button variant="danger" size="sm" icon={<CircleStop size={14} />} onClick={cancelActive}>Annuler</Button>}
              {!jobActive && <IconButton title="Fermer" onClick={() => setJobState(null)}><X size={15} /></IconButton>}
            </div>
          }
        >
          <div className="stack">
            <div className="row-wrap">
              <Badge tone={jobState.job.status === 'completed' ? 'success' : jobState.job.status === 'failed' ? 'danger' : jobState.job.status === 'cancelled' ? 'warn' : 'info'} dot={jobActive}>
                {jobState.job.status === 'completed' ? 'Terminé' : jobState.job.status === 'failed' ? 'Échec' : jobState.job.status === 'cancelled' ? 'Annulé' : jobState.job.status === 'running' ? 'En cours' : 'En file'}
              </Badge>
              <span className="muted small">{jobState.job.message}</span>
            </div>
            {(jobActive || jobState.job.status === 'failed') && (
              <ProgressBar value={jobState.job.progress} label={<><span>{jobState.job.message}</span><span>{Math.round(jobState.job.progress * 100)} %</span></>} tone={jobState.job.status === 'failed' ? 'danger' : 'accent'} />
            )}
            {jobState.job.error && jobState.job.status === 'failed' && <Notice tone="danger">{jobState.job.error}</Notice>}
            {jobState.job.logs && jobState.job.logs.length > 0 && (
              <div>
                <Button variant="ghost" size="sm" onClick={() => setShowJobLogs((v) => !v)}>{showJobLogs ? 'Masquer le journal' : 'Afficher le journal'}</Button>
                {showJobLogs && <div style={{ marginTop: 8 }}><LogView lines={jobState.job.logs} maxHeight={220} /></div>}
              </div>
            )}
          </div>
        </Card>
      )}

      {tab === 'local' && (
        <>
          <Card>
            <div className="row-wrap" style={{ justifyContent: 'space-between', gap: 12 }}>
              <div className="row-wrap">
                <Badge tone="info">{stats.models ?? models.length} modèle(s)</Badge>
                <Badge tone="neutral">{stats.pth ?? 0} PTH · {stats.onnx ?? 0} ONNX</Badge>
                <Badge tone="neutral">{formatBytes(stats.total_model_bytes || 0)}</Badge>
                <Badge tone="violet">{stats.indices ?? indices.length} index</Badge>
              </div>
              <div className="row-wrap">
                <div className="search-box">
                  <Search size={15} />
                  <input className="input" placeholder="Rechercher une voix, un tag…" value={search} onChange={(e) => setSearch(e.target.value)} />
                </div>
                {(['all', 'pth', 'onnx', 'fav'] as const).map((f) => (
                  <button key={f} className={cls('tab', filter === f && 'is-active')} onClick={() => setFilter(f)} style={{ padding: '6px 11px', fontSize: 12.5 }}>
                    {f === 'all' ? 'Tous' : f === 'pth' ? 'PTH' : f === 'onnx' ? 'ONNX' : '★ Favoris'}
                  </button>
                ))}
                <Button variant="soft" size="sm" icon={<Combine size={14} />} disabled={pths.length < 2 || jobActive} onClick={openMerge}>Fusionner</Button>
              </div>
            </div>
          </Card>

          {filtered.length === 0 ? (
            <Card>
              <EmptyState
                icon={<Boxes size={26} />}
                title={models.length === 0 ? 'Votre bibliothèque est vide' : 'Aucun résultat'}
                description={
                  models.length === 0
                    ? 'Importez des modèles .pth / .onnx / .index / .zip, un dossier complet, ou collez un lien Hugging Face pour détecter et installer automatiquement les voix.'
                    : 'Modifiez votre recherche ou changez de filtre.'
                }
                action={
                  <div className="row-wrap" style={{ justifyContent: 'center' }}>
                    <Button variant="primary" icon={<Upload size={15} />} onClick={() => setBulkOpen(true)}>Importer des fichiers</Button>
                    <Button variant="secondary" icon={<Link2 size={15} />} onClick={() => setTab('catalog')}>Lien Hugging Face</Button>
                  </div>
                }
              />
            </Card>
          ) : (
            <div className="model-grid">
              {filtered.map((m) => (
                <div className="model-card" key={m.id}>
                  <div className="row" style={{ gap: 12, alignItems: 'flex-start' }}>
                    <ModelAvatar model={m} />
                    <div className="main-col" style={{ flex: 1, minWidth: 0 }}>
                      <div className="row" style={{ gap: 6 }}>
                        <strong style={{ fontSize: 15, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={m.display_name}>{m.display_name}</strong>
                        {m.favorite && <Star size={13} fill="#fbbf24" color="#fbbf24" />}
                      </div>
                      <span className="muted small" style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={m.filename}>{m.filename}</span>
                      <div className="row-wrap" style={{ marginTop: 7, gap: 5 }}>
                        <Badge tone={m.kind === 'onnx' ? 'violet' : 'info'}>{m.kind.toUpperCase()}</Badge>
                        {m.version && <Badge tone="neutral">{m.version}</Badge>}
                        {m.sr && <Badge tone="neutral">{m.sr / 1000} kHz</Badge>}
                        {m.f0 && <Badge tone="success">F0</Badge>}
                        {(m.n_spk || 1) > 1 && <Badge tone="warn">{m.n_spk} loc.</Badge>}
                        {m.index_path && <Badge tone="success">Index lié</Badge>}
                        {!m.valid && <Badge tone="danger">Checkpoint — extraire</Badge>}
                      </div>
                    </div>
                    <IconButton title={m.favorite ? 'Retirer des favoris' : 'Ajouter aux favoris'} className={cls(m.favorite && 'is-fav')} onClick={() => toggleFavorite(m)}>
                      <Heart size={15} fill={m.favorite ? 'currentColor' : 'none'} />
                    </IconButton>
                  </div>
                  {(m.info || m.tags?.length) && (
                    <div className="muted small" style={{ lineHeight: 1.45 }}>
                      {m.tags?.length ? m.tags.map((t: string) => <span key={t} className="badge badge-neutral" style={{ marginRight: 4, fontSize: 10.5 }}>#{t}</span>) : null}
                      {m.info || ''}
                    </div>
                  )}
                  <div className="row-between" style={{ marginTop: 'auto', gap: 8 }}>
                    <span className="muted small">{formatBytes(m.size_bytes)} · {formatTimeAgo(m.modified_at)}</span>
                    <div className="row" style={{ gap: 5 }}>
                      <IconButton title="Modifier (icône, couleur, index, notes)" onClick={() => openEdit(m)}><Pencil size={15} /></IconButton>
                      {m.kind === 'pth' && <IconButton title="Exporter en ONNX" onClick={() => startExport(m)}><Download size={15} /></IconButton>}
                      <IconButton title="Supprimer" className="is-danger" onClick={() => setDeleteTarget(m)}><Trash2 size={15} /></IconButton>
                    </div>
                  </div>
                  <div className="row" style={{ gap: 7 }}>
                    <Button variant="primary" size="sm" icon={<AudioLines size={14} />} style={{ flex: 1 }} disabled={!m.valid} onClick={() => navigate(`/convert?model=${encodeURIComponent(m.id)}`)}>Convertir</Button>
                    <Button variant="secondary" size="sm" icon={<Sparkles size={14} />} style={{ flex: 1 }} disabled={!m.valid} onClick={() => navigate(`/song?model=${encodeURIComponent(m.id)}`)}>Chanson</Button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </>
      )}

      {tab === 'indices' && (
        <Card
          title="Index FAISS de similarité"
          icon={<Database size={17} />}
          subtitle="Les index (.index) améliorent la ressemblance avec la voix d’origine. Liez un index à un modèle dans « Modifier »."
          actions={
            <>
              <input ref={indexRef} type="file" accept=".index" style={{ display: 'none' }} onChange={onIndexUpload} />
              <Button variant="primary" size="sm" icon={<Upload size={14} />} loading={indexUploading} onClick={() => indexRef.current?.click()}>Importer un index</Button>
            </>
          }
        >
          {indices.length === 0 ? (
            <EmptyState icon={<Database size={24} />} title="Aucun index" description="Importez un fichier .index (souvent fourni avec le modèle .pth sur Hugging Face) ou générez-le depuis l’entraînement." />
          ) : (
            <div className="stack-sm">
              {indices.map((ix) => (
                <div className="dataset-row" key={ix.filename}>
                  <div className="card-icon" style={{ width: 34, height: 34, display: 'grid', placeItems: 'center', flex: '0 0 auto' }}><Database size={15} /></div>
                  <div className="main-col">
                    <strong>{ix.filename}</strong>
                    <span>{formatBytes(ix.size_bytes)} · {formatTimeAgo(ix.modified_at)}{ix.used_by?.length ? ` · lié à ${ix.used_by.join(', ')}` : ' · non lié'}</span>
                  </div>
                  {ix.used_by?.length > 0 ? <Badge tone="success">Utilisé</Badge> : <Badge tone="neutral">Libre</Badge>}
                  <IconButton title="Supprimer l’index" className="is-danger" onClick={() => deleteIndex(ix)}><Trash2 size={15} /></IconButton>
                </div>
              ))}
            </div>
          )}
        </Card>
      )}

      {tab === 'catalog' && (
        <>
          <Card title="Importer depuis un lien Hugging Face" icon={<Link2 size={17} />} subtitle="Collez n’importe quel lien de dépôt, de dossier ou de fichier : les modèles de voix (.pth, .onnx, .index) sont détectés automatiquement.">
            <div className="hf-box stack">
              <div className="row-wrap" style={{ alignItems: 'flex-end' }}>
                <div style={{ flex: 1, minWidth: 260 }}>
                  <Field label="Lien Hugging Face" hint="Exemples : https://huggingface.co/wok000/vcclient_model · …/tree/main/rvc · …/blob/main/rvc/mavoix.pth · ou proprietaire/modele">
                    <input className="input mono" placeholder="https://huggingface.co/…" value={hfUrl} onChange={(e) => setHfUrl(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && inspectUrl()} />
                  </Field>
                </div>
                <Button variant="primary" icon={<Search size={15} />} loading={hfInspecting} onClick={inspectUrl}>Analyser le lien</Button>
              </div>
              {hfError && <Notice tone="warn">{hfError}</Notice>}
              {hfInspecting && <div className="muted small">Analyse du dépôt Hugging Face…</div>}
              {hfResult && (
                <div className="stack">
                  <div className="row-wrap">
                    <Badge tone="info">{hfResult.repo_type === 'dataset' ? 'Dataset' : 'Modèle'} · {hfResult.repo}</Badge>
                    <Badge tone="success">{hfResult.count} fichier(s) détecté(s)</Badge>
                    <Badge tone="neutral">{formatBytes(hfResult.total_size)}</Badge>
                    {hfResult.path && <Badge tone="violet">/{hfResult.path}</Badge>}
                  </div>
                  {hfResult.files?.length > 0 ? (
                    <>
                      <div className="row-wrap" style={{ justifyContent: 'space-between' }}>
                        <span className="muted small">Décochez les fichiers à ignorer, puis importez la sélection dans votre bibliothèque.</span>
                        <div className="row" style={{ gap: 6 }}>
                          <Button variant="ghost" size="sm" onClick={() => setHfSelected(Object.fromEntries(hfResult.files.map((f: any) => [f.path, true])))}>Tout sélectionner</Button>
                          <Button variant="ghost" size="sm" onClick={() => setHfSelected({})}>Tout désélectionner</Button>
                        </div>
                      </div>
                      <div className="stack-sm" style={{ maxHeight: 300, overflowY: 'auto' }}>
                        {hfResult.files.map((f: any) => {
                          const checked = !!hfSelected[f.path];
                          return (
                            <label key={f.path} className={cls('hf-file', checked && 'is-checked')}>
                              <input type="checkbox" checked={checked} onChange={(e) => setHfSelected((prev) => ({ ...prev, [f.path]: e.target.checked }))} />
                              <Badge tone={f.kind === 'pth' ? 'info' : f.kind === 'onnx' ? 'violet' : 'success'}>{f.kind.toUpperCase()}</Badge>
                              <span className="main-col" style={{ flex: 1, minWidth: 0 }}>
                                <strong style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{f.filename}</strong>
                                <span className="muted small">{f.folder || '/'}</span>
                              </span>
                              <span className="muted small">{f.size ? formatBytes(f.size) : '—'}</span>
                            </label>
                          );
                        })}
                      </div>
                      <div className="row-wrap">
                        <Button variant="primary" icon={<Download size={15} />} disabled={jobActive || Object.values(hfSelected).filter(Boolean).length === 0} onClick={importFromUrl}>
                          Importer la sélection ({Object.values(hfSelected).filter(Boolean).length})
                        </Button>
                        <a className="btn btn-soft btn-sm" href={`https://huggingface.co/${hfResult.repo_type === 'dataset' ? 'datasets/' : ''}${hfResult.repo}`} target="_blank" rel="noreferrer">Voir sur Hugging Face <ExternalLink size={12} /></a>
                      </div>
                    </>
                  ) : (
                    <Notice tone="info">Aucun modèle (.pth, .onnx ou .index) dans ce lien. Vérifiez le chemin ou ouvrez le dépôt pour choisir un sous-dossier.</Notice>
                  )}
                </div>
              )}
              {!hfResult && !hfError && (
                <div className="muted small">
                  Le lien est analysé à distance sans rien télécharger. Vous choisissez ensuite les voix à installer : elles sont rangées automatiquement dans <span className="mono">assets/weights</span>, <span className="mono">assets/onnx</span> et <span className="mono">assets/indices</span>.
                </div>
              )}
            </div>
          </Card>

          <Card
            title="Catalogue VCClient officiel"
            icon={<CloudDownload size={17} />}
            subtitle="Modèles publiés sur wok000/vcclient_model : voix RVC v1/v2, exports ONNX et index FAISS."
            actions={<Button variant="secondary" size="sm" icon={<RefreshCw size={14} />} loading={catalogLoading} onClick={() => loadCatalog(true)}>Actualiser</Button>}
          >
            <div className="stack">
              <div className="row-wrap" style={{ justifyContent: 'space-between' }}>
                <div className="row-wrap">
                  <button className={cls('tab', catalogFilter === 'all' && 'is-active')} style={{ padding: '5px 11px', fontSize: 12.5 }} onClick={() => setCatalogFilter('all')}>Tout</button>
                  {categories.map((c) => (
                    <button key={c} className={cls('tab', catalogFilter === c && 'is-active')} style={{ padding: '5px 11px', fontSize: 12.5 }} onClick={() => setCatalogFilter(c)}>{c}</button>
                  ))}
                </div>
                <div className="search-box">
                  <Search size={15} />
                  <input className="input" placeholder="Rechercher une voix…" value={catalogQuery} onChange={(e) => setCatalogQuery(e.target.value)} />
                </div>
              </div>
              {catalogLoading && catalog.length === 0 && <Spinner label="Chargement du catalogue Hugging Face…" />}
              {catalogError && <Notice tone="danger">{catalogError} <Button variant="secondary" size="sm" onClick={() => loadCatalog(true)}>Réessayer</Button></Notice>}
              {!catalogLoading && !catalogError && filteredCatalog.length === 0 && catalog.length > 0 && (
                <div className="muted small">Aucun modèle ne correspond à cette recherche.</div>
              )}
              <div className="model-grid">
                {filteredCatalog.map((item) => (
                  <div className="model-card" key={item.id}>
                    <div className="row" style={{ gap: 11, alignItems: 'flex-start' }}>
                      <div className="card-icon" style={{ width: 42, height: 42, display: 'grid', placeItems: 'center', flex: '0 0 auto' }}><CloudDownload size={19} /></div>
                      <div className="main-col" style={{ flex: 1, minWidth: 0 }}>
                        <strong style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={item.name}>{item.name}</strong>
                        <span className="muted small" style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{item.id}</span>
                        <div className="row-wrap" style={{ marginTop: 6, gap: 5 }}>
                          {item.has_pth && <Badge tone="info">PTH</Badge>}
                          {item.has_onnx && <Badge tone="violet">ONNX</Badge>}
                          {item.has_index && <Badge tone="success">Index</Badge>}
                          <Badge tone="neutral">{formatBytes(item.size_bytes)}</Badge>
                        </div>
                      </div>
                    </div>
                    <div className="muted small" style={{ fontSize: 11.5 }}>
                      {(item.files || []).map((f: any) => f.filename).join(' · ')}
                    </div>
                    <div className="row" style={{ marginTop: 'auto', gap: 6 }}>
                      <Button variant="primary" size="sm" icon={<Download size={14} />} style={{ flex: 1 }} disabled={jobActive} onClick={() => downloadRemote(item)}>Télécharger</Button>
                      <a className="btn btn-soft btn-sm" href={`https://huggingface.co/wok000/vcclient_model/tree/main/${item.id}`} target="_blank" rel="noreferrer"><ExternalLink size={13} /></a>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </Card>
        </>
      )}

      {/* Bulk import modal */}
      <Modal
        open={bulkOpen}
        onClose={() => !busyImport && setBulkOpen(false)}
        title="Importer dans la bibliothèque"
        wide
        footer={
          <>
            <Button variant="secondary" onClick={() => setBulkOpen(false)} disabled={busyImport}>Annuler</Button>
            <Button variant="primary" icon={<Upload size={15} />} loading={busyImport} disabled={pendingBulk.length === 0} onClick={runBulkImport}>
              Importer {pendingBulk.length || ''} fichier(s)
            </Button>
          </>
        }
      >
        <div className="stack">
          <FileDrop
            accept=".pth,.onnx,.index,.zip"
            multiple
            files={pendingBulk}
            disabled={busyImport}
            onFiles={(fs) => setPendingBulk((prev) => [...prev, ...fs])}
            label="Déposez modèles, index ou archives ZIP"
            hint="Import en masse : .pth, .onnx, .index et .zip (les archives sont extraites automatiquement)"
          />
          {pendingBulk.length > 0 && (
            <div className="stack-sm" style={{ maxHeight: 180, overflowY: 'auto' }}>
              {pendingBulk.map((f, i) => (
                <div className="dataset-row" key={`${f.name}-${i}`} style={{ padding: '7px 10px' }}>
                  <FileBox size={15} style={{ color: 'var(--accent)' }} />
                  <div className="main-col"><strong>{f.name}</strong><span>{formatBytes(f.size)}</span></div>
                  <IconButton title="Retirer" onClick={() => setPendingBulk((prev) => prev.filter((_, idx) => idx !== i))}><X size={14} /></IconButton>
                </div>
              ))}
            </div>
          )}
          <Notice tone="info">Les fichiers déjà présents ne sont jamais écrasés : un suffixe numérique est ajouté si nécessaire. Pour un dépôt Hugging Face entier, utilisez l’onglet « Hugging Face & catalogue ».</Notice>
        </div>
      </Modal>

      {/* Folder import modal */}
      <Modal
        open={folderOpen}
        onClose={() => !busyImport && setFolderOpen(false)}
        title="Importer un dossier local"
        footer={
          <>
            <Button variant="secondary" onClick={() => setFolderOpen(false)} disabled={busyImport}>Annuler</Button>
            <Button variant="primary" icon={<FolderInput size={15} />} loading={busyImport} disabled={!folderPath.trim()} onClick={runFolderImport}>Importer le dossier</Button>
          </>
        }
      >
        <div className="stack">
          <Field label="Chemin absolu du dossier" hint="Tous les .pth, .onnx, .index et .zip du dossier (et de ses sous-dossiers) sont importés automatiquement.">
            <input className="input" placeholder="C:\\Users\\moi\\Modeles\\voix" value={folderPath} onChange={(e) => setFolderPath(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && runFolderImport()} autoFocus />
          </Field>
          <Notice tone="info">Idéal pour importer en une fois une collection de voix téléchargée ou un dossier de sauvegarde RVC.</Notice>
        </div>
      </Modal>

      {/* Edit modal */}
      <Modal
        open={!!editModel}
        onClose={() => setEditModel(null)}
        title={`Modifier · ${editModel?.display_name || ''}`}
        wide
        footer={
          <>
            {editModel?.kind === 'pth' && (
              <Button variant="soft" icon={<Layers size={15} />} onClick={() => { const m = editModel; setEditModel(null); openExtract(m); }}>Extraire un petit modèle</Button>
            )}
            <Button variant="secondary" onClick={() => setEditModel(null)}>Annuler</Button>
            <Button variant="primary" icon={<Pencil size={15} />} loading={savingEdit} onClick={saveEdit}>Enregistrer</Button>
          </>
        }
      >
        {editModel && (
          <div className="stack">
            <div className="row" style={{ gap: 14, alignItems: 'center' }}>
              <ModelAvatar model={{ ...editModel, icon: editForm.icon, color: editForm.color }} />
              <div className="main-col" style={{ flex: 1 }}>
                <Field label="Nom affiché">
                  <input className="input" value={editForm.display_name} onChange={(e) => setEditForm({ ...editForm, display_name: e.target.value })} />
                </Field>
                <span className="muted small mono">{editModel.filename}</span>
              </div>
            </div>
            <div>
              <div className="field-label" style={{ marginBottom: 7 }}>Icône du modèle</div>
              <div className="emoji-grid">
                <button type="button" className={cls('emoji-choice', !editForm.icon && 'is-active')} title="Icône par défaut" onClick={() => setEditForm({ ...editForm, icon: '' })}>
                  {editModel.kind === 'onnx' ? <Layers size={18} /> : <AudioLines size={18} />}
                </button>
                {EMOJIS.map((em) => (
                  <button type="button" key={em} className={cls('emoji-choice', editForm.icon === em && 'is-active')} onClick={() => setEditForm({ ...editForm, icon: em })}>{em}</button>
                ))}
              </div>
            </div>
            <div>
              <div className="field-label" style={{ marginBottom: 7 }}>Couleur de l’avatar</div>
              <div className="row-wrap">
                {COLORS.map((c) => (
                  <button type="button" key={c.id} title={c.label} className={cls('color-choice', editForm.color === c.id && 'is-active')} style={{ background: c.swatch }} onClick={() => setEditForm({ ...editForm, color: c.id })} />
                ))}
              </div>
            </div>
            <div className="form-grid">
              <Field label="Index FAISS associé">
                <select className="select" value={editForm.index_path} onChange={(e) => setEditForm({ ...editForm, index_path: e.target.value })}>
                  <option value="">Aucun index</option>
                  {indices.map((ix) => <option key={ix.filename} value={ix.filename}>{ix.filename}</option>)}
                </select>
              </Field>
              <Field label="Tags (séparés par des virgules)">
                <input className="input" placeholder="anime, chant, français…" value={editForm.tags} onChange={(e) => setEditForm({ ...editForm, tags: e.target.value })} />
              </Field>
            </div>
            {editModel.kind === 'pth' && (
              <Field label="Description intégrée au modèle (info)">
                <input className="input" value={editForm.info} onChange={(e) => setEditForm({ ...editForm, info: e.target.value })} />
              </Field>
            )}
            <Field label="Notes personnelles">
              <textarea className="input" rows={3} value={editForm.notes} onChange={(e) => setEditForm({ ...editForm, notes: e.target.value })} placeholder="Réglages conseillés, pitch, provenance…" />
            </Field>
            <label className="row" style={{ fontSize: 13, color: 'var(--text-soft)', gap: 8 }}>
              <input type="checkbox" checked={editForm.favorite} onChange={(e) => setEditForm({ ...editForm, favorite: e.target.checked })} />
              Marquer comme favori (épinglé en premier)
            </label>
          </div>
        )}
      </Modal>

      {/* Delete modal */}
      <Modal
        open={!!deleteTarget}
        onClose={() => setDeleteTarget(null)}
        title="Supprimer le modèle"
        footer={
          <>
            <Button variant="secondary" onClick={() => setDeleteTarget(null)}>Annuler</Button>
            <Button variant="danger" icon={<Trash2 size={15} />} onClick={confirmDelete}>Supprimer définitivement</Button>
          </>
        }
      >
        <p>Supprimer <strong>{deleteTarget?.display_name}</strong> ({deleteTarget?.filename}) ? Le fichier sera effacé du disque. Les index associés ne sont pas supprimés.</p>
      </Modal>

      {/* Merge modal */}
      <Modal
        open={mergeOpen}
        onClose={() => setMergeOpen(false)}
        title="Fusionner deux modèles"
        footer={
          <>
            <Button variant="secondary" onClick={() => setMergeOpen(false)}>Annuler</Button>
            <Button variant="primary" icon={<Combine size={15} />} disabled={pths.length < 2} onClick={runMerge}>Lancer la fusion</Button>
          </>
        }
      >
        <div className="stack">
          <div className="form-grid">
            <Field label="Modèle A (poids alpha)">
              <select className="select" value={mergeForm.model_a} onChange={(e) => setMergeForm({ ...mergeForm, model_a: e.target.value })}>
                {pths.map((m) => <option key={m.id} value={m.id}>{m.display_name}</option>)}
              </select>
            </Field>
            <Field label="Modèle B (poids 1 − alpha)">
              <select className="select" value={mergeForm.model_b} onChange={(e) => setMergeForm({ ...mergeForm, model_b: e.target.value })}>
                {pths.map((m) => <option key={m.id} value={m.id}>{m.display_name}</option>)}
              </select>
            </Field>
          </div>
          <Slider label="Dosage alpha" value={mergeForm.alpha} min={0} max={1} step={0.01} onChange={(v) => setMergeForm({ ...mergeForm, alpha: v })} format={(v) => `${Math.round(v * 100)} % A / ${Math.round((1 - v) * 100)} % B`} hint="Les deux modèles doivent partager la même version, fréquence et option F0." />
          <Field label="Nom du fichier résultat">
            <input className="input" placeholder="fusion_voixA_voixB.pth" value={mergeForm.filename} onChange={(e) => setMergeForm({ ...mergeForm, filename: e.target.value })} />
          </Field>
        </div>
      </Modal>

      {/* Extract modal */}
      <Modal
        open={!!extractSource}
        onClose={() => setExtractSource(null)}
        title="Extraire un petit modèle d’inférence"
        footer={
          <>
            <Button variant="secondary" onClick={() => setExtractSource(null)}>Annuler</Button>
            <Button variant="primary" icon={<Layers size={15} />} onClick={runExtract}>Extraire</Button>
          </>
        }
      >
        <div className="stack">
          <Notice tone="info">Source : <strong>{extractSource?.filename}</strong>. L’extraction retire l’optimiseur et le discriminateur pour créer un .pth léger prêt pour la conversion.</Notice>
          <div className="form-grid-3">
            <Field label="Nom du fichier"><input className="input" value={extractForm.filename} onChange={(e) => setExtractForm({ ...extractForm, filename: e.target.value })} /></Field>
            <Field label="Fréquence">
              <select className="select" value={extractForm.sr} onChange={(e) => setExtractForm({ ...extractForm, sr: parseInt(e.target.value) })}>
                <option value={0}>Auto</option><option value={32000}>32 kHz</option><option value={40000}>40 kHz</option><option value={48000}>48 kHz</option>
              </select>
            </Field>
            <Field label="F0">
              <select className="select" value={extractForm.f0} onChange={(e) => setExtractForm({ ...extractForm, f0: e.target.value })}>
                <option value="auto">Auto</option><option value="oui">Avec F0</option><option value="non">Sans F0</option>
              </select>
            </Field>
          </div>
        </div>
      </Modal>
    </div>
  );
}
