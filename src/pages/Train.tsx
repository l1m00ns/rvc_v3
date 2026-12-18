import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import {
  Activity,
  ArrowRight,
  AudioLines,
  Check,
  ChevronRight,
  CircleStop,
  Clock,
  Database,
  FileAudio,
  FolderInput,
  GraduationCap,
  Info,
  Layers,
  ListMusic,
  Play,
  Plus,
  RefreshCw,
  Rocket,
  Settings2,
  Sparkles,
  Square,
  Terminal,
  Trash2,
  Upload,
  UserPlus,
  Users,
  Wand2,
  X,
  Zap,
} from 'lucide-react';
import {
  AUDIO_ACCEPT,
  apiDelete,
  apiGet,
  apiPatch,
  apiPost,
  apiPostForm,
  cancelJob,
  errorMessage,
  getJob,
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
  Toggle,
  cls,
  formatBytes,
  formatDuration,
  formatTimeAgo,
  useToast,
} from '../components/ui';

const SR_OPTIONS = [32000, 40000, 48000];
const LOG_NAMES = [
  { id: 'train.log', label: 'Entraînement' },
  { id: 'preprocess.log', label: 'Prétraitement' },
  { id: 'extract.log', label: 'F0 / HuBERT' },
  { id: 'index.log', label: 'Index' },
];

function MetricsChart({ metrics }: { metrics: any[] }) {
  if (!metrics || metrics.length === 0) {
    return <div className="muted small" style={{ padding: '28px 0', textAlign: 'center' }}>Les courbes de perte apparaîtront dès le premier lot d’entraînement.</div>;
  }
  const W = 640;
  const H = 190;
  const padL = 38;
  const padR = 14;
  const padT = 12;
  const padB = 24;
  const series = [
    { key: 'loss_gen', label: 'Perte générateur', color: '#2dd4bf' },
    { key: 'loss_disc', label: 'Perte discriminateur', color: '#fbbf24' },
    { key: 'loss_mel', label: 'Perte mél', color: '#a78bfa' },
    { key: 'loss_kl', label: 'Perte KL', color: '#f472b6' },
  ];
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const n = metrics.length;
  const x = (i: number) => padL + (n <= 1 ? plotW / 2 : (i / (n - 1)) * plotW);
  const scales: Record<string, { min: number; max: number }> = {};
  for (const s of series) {
    const vals = metrics.map((m) => Number(m[s.key] ?? 0)).filter((v) => isFinite(v));
    const min = vals.length ? Math.min(...vals) : 0;
    const max = vals.length ? Math.max(...vals) : 1;
    scales[s.key] = { min, max: max > min ? max : min + 1 };
  }
  const y = (key: string, v: number) => {
    const sc = scales[key];
    const t = (v - sc.min) / (sc.max - sc.min);
    return padT + plotH - Math.max(0, Math.min(1, t)) * plotH;
  };
  const latest = metrics[metrics.length - 1];
  return (
    <div>
      <svg className="metric-chart" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label="Courbes des pertes d'entraînement">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <line key={t} x1={padL} x2={W - padR} y1={padT + t * plotH} y2={padT + t * plotH} stroke="rgba(148,163,184,0.12)" strokeWidth={1} />
        ))}
        {[0, 0.5, 1].map((t) => (
          <text key={t} x={padL - 6} y={padT + t * plotH + 4} textAnchor="end" fontSize={9} fill="#6b7c93">
            {Math.round((1 - t) * 100)}%
          </text>
        ))}
        {series.map((s) => {
          const pts = metrics.map((m, i) => `${x(i).toFixed(1)},${y(s.key, Number(m[s.key] ?? 0)).toFixed(1)}`).join(' ');
          return <polyline key={s.key} points={pts} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" opacity={0.95} />;
        })}
        {n > 0 && (
          <text x={padL} y={H - 7} fontSize={9} fill="#6b7c93">époque {metrics[0]?.epoch ?? '—'}</text>
        )}
        {n > 0 && (
          <text x={W - padR} y={H - 7} textAnchor="end" fontSize={9} fill="#6b7c93">époque {latest?.epoch ?? '—'}</text>
        )}
      </svg>
      <div className="chart-legend">
        {series.map((s) => (
          <span key={s.key}>
            <span className="legend-dot" style={{ background: s.color }} />
            {s.label} : <strong style={{ color: 'var(--text)' }}>{Number(latest?.[s.key] ?? 0).toFixed(2)}</strong>
          </span>
        ))}
        <span>· {n} point(s) · lr {latest?.lr ? Number(latest.lr).toExponential(1) : '—'}</span>
      </div>
    </div>
  );
}

function formatExperimentStatus(e: any): { label: string; tone: 'neutral' | 'success' | 'warn' | 'danger' | 'info' | 'violet' } {
  if (e.active_job) return { label: 'En cours', tone: 'info' };
  const st = e.stages || {};
  if (st.train?.done) return { label: 'Modèle prêt', tone: 'success' };
  if (st.train?.last?.status === 'error') return { label: 'Erreur', tone: 'danger' };
  if (e.ready_to_train) return { label: 'Prêt à entraîner', tone: 'violet' };
  if (st.preprocess?.done) return { label: 'Préparé', tone: 'warn' };
  if (e.has_dataset) return { label: 'Dataset', tone: 'neutral' };
  return { label: 'Brouillon', tone: 'neutral' };
}

export default function Train() {
  const toast = useToast();
  const navigate = useNavigate();
  const [search, setSearch] = useSearchParams();
  const [experiments, setExperiments] = useState<any[]>([]);
  const [selectedId, setSelectedId] = useState<string>('');
  const [exp, setExp] = useState<any>(null);
  const [dataset, setDataset] = useState<any[]>([]);
  const [assets, setAssets] = useState<any[]>([]);
  const [loadingList, setLoadingList] = useState(true);
  const [loadingExp, setLoadingExp] = useState(false);

  const [createOpen, setCreateOpen] = useState(false);
  const [createForm, setCreateForm] = useState<any>({
    name: '',
    version: 'v2',
    sr: 48000,
    f0: true,
    epochs: 100,
    batch_size: 4,
    save_every: 5,
    speaker_name: 'Voix principale',
  });
  const [creating, setCreating] = useState(false);

  const [settings, setSettings] = useState<any>({
    epochs: 100,
    batch_size: 4,
    save_every: 5,
    f0_method: 'rmvpe',
    device: 'auto',
    allow_missing_pretrained: false,
  });
  const [f0Methods, setF0Methods] = useState<Record<string, boolean>>({});
  const [savingSettings, setSavingSettings] = useState(false);

  const [uploading, setUploading] = useState(false);
  const [uploadSpeaker, setUploadSpeaker] = useState(0);
  const [pendingFiles, setPendingFiles] = useState<File[]>([]);
  const [folderPath, setFolderPath] = useState('');
  const [newSpeaker, setNewSpeaker] = useState('');
  const [addingSpeaker, setAddingSpeaker] = useState(false);

  const [job, setJob] = useState<Job | null>(null);
  const [logName, setLogName] = useState('train.log');
  const [logContent, setLogContent] = useState('');
  const [logLoading, setLogLoading] = useState(false);
  const [deleteOpen, setDeleteOpen] = useState(false);

  const jobAbortRef = useRef<{ aborted: boolean } | null>(null);
  const polledJobIdRef = useRef<string>('');
  const fileInputRef = useRef<HTMLInputElement>(null);
  const logBoxRef = useRef<HTMLDivElement | null>(null);

  const loadList = useCallback(async (select?: string) => {
    try {
      const res = await apiGet('/api/training/experiments');
      const list = res.experiments || [];
      setExperiments(list);
      const fromQuery = select || search.get('exp') || '';
      setSelectedId((prev) => {
        const want = fromQuery || prev;
        if (want && list.some((e: any) => e.id === want)) return want;
        return list[0]?.id || '';
      });
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setLoadingList(false);
    }
  }, [toast, search]);

  useEffect(() => {
    loadList();
    Promise.all([apiGet('/api/f0/methods'), apiGet('/api/assets')])
      .then(([f0, a]) => {
        setF0Methods(f0.methods || {});
        setAssets(a.assets || []);
        setSettings((s: any) => ({ ...s, f0_method: f0.methods?.['rmvpe'] ? 'rmvpe' : f0.default || s.f0_method }));
      })
      .catch(() => {});
    return () => {
      if (jobAbortRef.current) jobAbortRef.current.aborted = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const loadDetail = useCallback(async (id: string, silent = false) => {
    if (!id) {
      setExp(null);
      setDataset([]);
      return;
    }
    if (!silent) setLoadingExp(true);
    try {
      const [e, d] = await Promise.all([
        apiGet(`/api/training/experiments/${encodeURIComponent(id)}`),
        apiGet(`/api/training/experiments/${encodeURIComponent(id)}/dataset`),
      ]);
      const summary = e.experiment;
      setExp(summary);
      setDataset(d.entries || []);
      setSettings((s: any) => ({
        ...s,
        epochs: summary.epochs ?? 100,
        batch_size: summary.batch_size ?? 4,
        save_every: Math.min(summary.save_every ?? 5, summary.epochs ?? 100),
        f0_method: summary.stages?.f0?.last?.method || s.f0_method,
      }));
      if (summary.active_job && summary.active_job.id !== polledJobIdRef.current) {
        pollJob(summary.active_job.id);
      }
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setLoadingExp(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!selectedId) {
      setExp(null);
      setDataset([]);
      return;
    }
    if (jobAbortRef.current) jobAbortRef.current.aborted = true;
    jobAbortRef.current = null;
    polledJobIdRef.current = '';
    setJob(null);
    loadDetail(selectedId);
    // Update ?exp= in URL without adding history entries.
    if (search.get('exp') !== selectedId) {
      const next = new URLSearchParams(search);
      next.set('exp', selectedId);
      setSearch(next, { replace: true });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedId]);

  const loadLog = useCallback(async (id: string, name: string, silent = false) => {
    if (!id) return;
    if (!silent) setLogLoading(true);
    try {
      const res = await apiGet(`/api/training/experiments/${encodeURIComponent(id)}/logs?name=${encodeURIComponent(name)}&tail=600`);
      setLogContent(res.content || '');
    } catch {
      setLogContent('');
    } finally {
      setLogLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!selectedId) return;
    loadLog(selectedId, logName);
    const t = window.setInterval(() => loadLog(selectedId, logName, true), 4000);
    return () => window.clearInterval(t);
  }, [selectedId, logName, loadLog]);

  // Poll the active job (progress, logs) and refresh the experiment when it ends.
  const pollJob = useCallback(async (jobId: string) => {
    if (jobAbortRef.current) jobAbortRef.current.aborted = true;
    const controller = { aborted: false };
    jobAbortRef.current = controller;
    polledJobIdRef.current = jobId;
    try {
      const started = await getJob(jobId, 400);
      setJob(started);
      const final = await watchJob(jobId, (j) => setJob(j), { interval: 1000, logs: 400, signal: controller });
      if (controller.aborted) return;
      setJob(final);
      const expIdNow = selectedId;
      if (final.status === 'completed') toast.success('Tâche terminée avec succès');
      else if (final.status === 'failed') toast.error(final.error || 'La tâche a échoué');
      else if (final.status === 'cancelled') toast.info('Tâche annulée');
      polledJobIdRef.current = '';
      await loadList(expIdNow);
      await loadDetail(expIdNow, true);
      await loadLog(expIdNow, logName, true);
    } catch (err) {
      if (!controller.aborted) toast.error(errorMessage(err));
    }
  }, [selectedId, loadList, loadDetail, loadLog, logName, toast]);

  const submitJob = async (request: () => Promise<any>) => {
    try {
      const res = await request();
      setJob(res.job);
      pollJob(res.job.id);
      loadList(selectedId);
      toast.info('Tâche lancée');
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const runStage = (stage: 'preprocess' | 'f0' | 'features' | 'index' | 'train') => {
    if (!exp) return;
    const base = `/api/training/experiments/${encodeURIComponent(exp.id)}`;
    const options = {
      epochs: settings.epochs,
      batch_size: settings.batch_size,
      save_every: settings.save_every,
      allow_missing_pretrained: settings.allow_missing_pretrained,
      device: settings.device === 'auto' ? undefined : settings.device,
    };
    if (stage === 'preprocess') submitJob(() => apiPost(`${base}/preprocess`, {}));
    else if (stage === 'f0') submitJob(() => apiPost(`${base}/f0`, { f0_method: settings.f0_method }));
    else if (stage === 'features') submitJob(() => apiPost(`${base}/features`, {}));
    else if (stage === 'index') submitJob(() => apiPost(`${base}/index`, {}));
    else submitJob(() => apiPost(`${base}/train`, { ...options, options }));
  };

  const runPipeline = () => {
    if (!exp) return;
    if (!exp.has_dataset) {
      toast.info('Importez d’abord des fichiers audio');
      return;
    }
    if (!window.confirm(`Lancer le pipeline complet pour « ${exp.name} » ?\n\nLes étapes déjà terminées seront ignorées. L’entraînement continuera en arrière-plan.`)) return;
    const options = {
      epochs: settings.epochs,
      batch_size: settings.batch_size,
      save_every: settings.save_every,
      allow_missing_pretrained: settings.allow_missing_pretrained,
      device: settings.device === 'auto' ? undefined : settings.device,
    };
    submitJob(() => apiPost(`/api/training/experiments/${encodeURIComponent(exp.id)}/auto-train`, { f0_method: settings.f0_method, skip_done: true, options }));
  };

  const saveSettings = async () => {
    if (!exp) return;
    setSavingSettings(true);
    try {
      await apiPatch(`/api/training/experiments/${encodeURIComponent(exp.id)}`, {
        epochs: settings.epochs,
        batch_size: settings.batch_size,
        save_every: settings.save_every,
      });
      toast.success('Réglages enregistrés');
      await loadDetail(exp.id, true);
      await loadList(exp.id);
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setSavingSettings(false);
    }
  };

  const createExperiment = async () => {
    if (!createForm.name.trim()) {
      toast.info('Donnez un nom à l’expérience');
      return;
    }
    setCreating(true);
    try {
      const res = await apiPost('/api/training/experiments', createForm);
      const id = res.experiment.id;
      toast.success(`Expérience « ${res.experiment.name} » créée`);
      setCreateOpen(false);
      setCreateForm({ name: '', version: 'v2', sr: 48000, f0: true, epochs: 100, batch_size: 4, save_every: 5, speaker_name: 'Voix principale' });
      await loadList(id);
      setSelectedId(id);
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setCreating(false);
    }
  };

  const uploadDataset = async () => {
    if (!exp || pendingFiles.length === 0) {
      toast.info('Ajoutez des fichiers audio');
      return;
    }
    setUploading(true);
    try {
      const form = new FormData();
      form.append('speaker_id', String(uploadSpeaker));
      for (const f of pendingFiles) form.append('files', f);
      const res = await apiPostForm(`/api/training/experiments/${encodeURIComponent(exp.id)}/dataset`, form);
      if (res.errors && res.errors.length > 0) {
        toast.error(`${res.errors.length} fichier(s) ignoré(s) : ${res.errors[0].error}`);
      }
      if (res.added?.length) toast.success(`${res.added.length} fichier(s) ajouté(s) au dataset`);
      setPendingFiles([]);
      await loadDetail(exp.id, true);
      await loadList(exp.id);
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setUploading(false);
    }
  };

  const importFolder = async () => {
    if (!exp) return;
    if (!folderPath.trim()) {
      toast.info('Indiquez le chemin d’un dossier local');
      return;
    }
    try {
      const res = await apiPost(`/api/training/experiments/${encodeURIComponent(exp.id)}/dataset/folder`, { folder: folderPath.trim(), speaker_id: uploadSpeaker, recursive: true });
      toast.success(`${res.count} fichier(s) importé(s) depuis le dossier`);
      setFolderPath('');
      await loadDetail(exp.id, true);
      await loadList(exp.id);
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const removeEntry = async (entryId: string) => {
    if (!exp) return;
    try {
      await apiDelete(`/api/training/experiments/${encodeURIComponent(exp.id)}/dataset/${encodeURIComponent(entryId)}`);
      toast.success('Fichier retiré du dataset');
      await loadDetail(exp.id, true);
      await loadList(exp.id);
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const addSpeaker = async () => {
    if (!exp || !newSpeaker.trim()) return;
    setAddingSpeaker(true);
    try {
      await apiPost(`/api/training/experiments/${encodeURIComponent(exp.id)}/speakers`, { name: newSpeaker.trim() });
      setNewSpeaker('');
      toast.success('Locuteur ajouté');
      await loadDetail(exp.id, true);
      await loadList(exp.id);
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setAddingSpeaker(false);
    }
  };

  const removeSpeaker = async (speakerId: number) => {
    if (!exp) return;
    if (!window.confirm('Supprimer ce locuteur ? Ses fichiers seront réaffectés au locuteur principal.')) return;
    try {
      await apiDelete(`/api/training/experiments/${encodeURIComponent(exp.id)}/speakers/${speakerId}`);
      toast.success('Locuteur supprimé');
      await loadDetail(exp.id, true);
      await loadList(exp.id);
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const cancelActiveJob = async () => {
    if (!job) return;
    try {
      await cancelJob(job.id);
      toast.info('Annulation demandée — l’état est sauvegardé');
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const deleteExperiment = async () => {
    if (!exp) return;
    try {
      await apiDelete(`/api/training/experiments/${encodeURIComponent(exp.id)}`);
      toast.success('Expérience supprimée');
      setDeleteOpen(false);
      setSelectedId('');
      await loadList();
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const activeJob = job && isJobActive(job) ? job : exp?.active_job && !job ? (exp.active_job as Job) : null;
  const busy = !!activeJob;
  const etaInfo = (() => {
    if (!activeJob || !activeJob.started_at || activeJob.progress <= 0.02) return null;
    const elapsed = Math.max(0, Date.now() / 1000 - activeJob.started_at);
    const remaining = Math.max(0, (elapsed * (1 - activeJob.progress)) / activeJob.progress);
    const speed = activeJob.progress / elapsed;
    const fmt = (s: number) => {
      if (s < 60) return `${Math.round(s)} s`;
      if (s < 3600) return `${Math.floor(s / 60)} min ${String(Math.round(s % 60)).padStart(2, '0')} s`;
      return `${Math.floor(s / 3600)} h ${String(Math.floor((s % 3600) / 60)).padStart(2, '0')} min`;
    };
    return { elapsed: fmt(elapsed), remaining: fmt(remaining), speed: `${(speed * 100).toFixed(2)} %/s` };
  })();
  const activeStage = activeJob?.meta?.stage || (exp?.stages?.train?.last?.status === 'running' ? 'train' : null);
  const pretrainAssetId = exp?.version === 'v1' ? 'pretrained_v1' : 'pretrained_v2';
  const pretrainInstalled = assets.find((a) => a.id === pretrainAssetId)?.installed;

  if (loadingList && experiments.length === 0) {
    return (
      <div className="page-stack">
        <Card><Spinner label="Chargement des expériences…" /></Card>
      </div>
    );
  }

  const status = exp ? formatExperimentStatus(exp) : null;
  const stages = exp?.stages || {};
  const stageDefs = [
    { id: 'preprocess', num: 1, title: 'Prétraitement', sub: stages.preprocess?.done ? `${stages.preprocess.slices} segments` : `${dataset.length} fichier(s)`, done: !!stages.preprocess?.done },
    { id: 'f0', num: 2, title: 'Extraction F0', sub: stages.f0?.done ? `${stages.f0.count} courbes` : stages.f0?.count ? `${stages.f0.count}/${stages.f0.slices}` : 'hauteur de voix', done: !!stages.f0?.done },
    { id: 'features', num: 3, title: 'HuBERT', sub: stages.features?.done ? `${stages.features.count} vecteurs` : stages.features?.count ? `${stages.features.count}/${stages.features.total ?? '—'}` : `dim ${exp?.version === 'v1' ? 256 : 768}`, done: !!stages.features?.done },
    { id: 'index', num: 4, title: 'Index FAISS', sub: stages.index?.done ? `${(stages.index.indexes || []).length} index` : 'similarité', done: !!stages.index?.done },
    { id: 'train', num: 5, title: 'Entraînement GAN', sub: stages.train?.done ? `époque ${stages.train.epoch}/${stages.train.target_epochs ?? exp?.epochs}` : stages.train?.epoch ? `époque ${stages.train.epoch}/${exp?.epochs}` : `${exp?.epochs ?? 100} époques`, done: !!stages.train?.done },
  ] as const;

  return (
    <div className="page-stack">
      <div className="train-layout">
        <Card
          title="Expériences"
          icon={<GraduationCap size={17} />}
          subtitle={`${experiments.length} voix en préparation ou prêtes`}
          actions={
            <Button variant="primary" size="sm" icon={<Plus size={15} />} onClick={() => setCreateOpen(true)}>
              Nouvelle
            </Button>
          }
        >
          {experiments.length === 0 ? (
            <EmptyState
              icon={<Sparkles size={24} />}
              title="Créez votre première voix"
              description="Une expérience regroupe votre dataset, les étapes de préparation et l’entraînement RVC."
              action={
                <Button variant="primary" icon={<Plus size={15} />} onClick={() => setCreateOpen(true)}>
                  Créer une expérience
                </Button>
              }
            />
          ) : (
            <div className="exp-list">
              {experiments.map((e) => {
                const st = formatExperimentStatus(e);
                return (
                  <button key={e.id} className={cls('exp-item', e.id === selectedId && 'is-active')} onClick={() => setSelectedId(e.id)}>
                    <div className="row-between">
                      <strong title={e.name}>{e.name}</strong>
                      <Badge tone={st.tone as any} dot={!!e.active_job}>{st.label}</Badge>
                    </div>
                    <span>
                      {e.version?.toUpperCase()} · {e.sr ? `${e.sr / 1000} kHz` : ''} · {e.f0 ? 'F0' : 'sans F0'} · {e.speakers?.length || 1} loc.
                    </span>
                    <span>
                      Époque {e.stages?.train?.epoch ?? 0}/{e.epochs ?? '—'} · {e.dataset_count ?? e.dataset_files ?? 0} fichier(s)
                    </span>
                  </button>
                );
              })}
            </div>
          )}
        </Card>

        <div className="stack">
          {!exp ? (
            <Card>
              <EmptyState
                icon={<GraduationCap size={26} />}
                title="Sélectionnez ou créez une expérience"
                description="Importez quelques minutes de voix propre (10–30 min recommandées), puis laissez le pipeline préparer les données et entraîner le modèle."
                action={
                  <Button variant="primary" icon={<Plus size={15} />} onClick={() => setCreateOpen(true)}>
                    Nouvelle expérience
                  </Button>
                }
              />
            </Card>
          ) : (
            <>
              <Card
                title={
                  <span className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
                    {exp.name}
                    {status && <Badge tone={status.tone as any} dot={!!activeJob}>{status.label}</Badge>}
                  </span>
                }
                subtitle={`${exp.version?.toUpperCase()} · ${exp.sr} Hz · ${exp.f0 ? 'avec F0' : 'sans F0'} · ${exp.speakers?.length || 1} locuteur(s) · créée ${exp.created_at ? new Date(exp.created_at).toLocaleDateString() : ''}`}
                icon={<Wand2 size={17} />}
                actions={
                  <>
                    <IconButton title="Rafraîchir" onClick={() => loadDetail(exp.id)} disabled={loadingExp}>
                      <RefreshCw size={16} className={loadingExp ? 'spin' : ''} />
                    </IconButton>
                    <IconButton title="Supprimer l’expérience" className="is-danger" onClick={() => setDeleteOpen(true)} disabled={busy}>
                      <Trash2 size={16} />
                    </IconButton>
                    <Button variant="primary" icon={<Rocket size={16} />} disabled={!exp.has_dataset || busy} onClick={runPipeline}>
                      Pipeline complet
                    </Button>
                  </>
                }
              >
                <div className="stack">
                  {!pretrainInstalled && (
                    <Notice tone="warn">
                      <strong>Poids pré-entraînés {exp.version?.toUpperCase()} non installés</strong> ({pretrainAssetId}). L’entraînement nécessite ces fichiers pour converger rapidement :{' '}
                      <Link to="/resources">les installer dans Ressources</Link>. Vous pouvez aussi activer « Autoriser l’entraînement sans pré-entraîné » dans les réglages avancés (qualité moindre).
                    </Notice>
                  )}
                  {stages.train?.done && stages.train?.model_ready && (
                    <div className="notice notice-success" style={{ alignItems: 'center' }}>
                      <Sparkles size={18} />
                      <div style={{ flex: 1 }}>
                        <strong>Modèle prêt :</strong> {exp.model_id || `${exp.id}.pth`} · époque {stages.train.epoch}/{stages.train.target_epochs ?? exp.epochs}. Vous pouvez le convertir ou l’exporter en ONNX.
                      </div>
                      <Button variant="primary" size="sm" icon={<AudioLines size={14} />} onClick={() => navigate(`/convert?model=${encodeURIComponent(exp.model_id || `${exp.id}.pth`)}`)}>
                        Convertir
                      </Button>
                      <Button variant="soft" size="sm" onClick={() => navigate('/models')}>
                        Gérer / ONNX
                      </Button>
                    </div>
                  )}

                  <div className="stage-grid">
                    {stageDefs.map((s) => {
                      const isActive = activeStage === s.id && busy;
                      return (
                        <div key={s.id} className={cls('stage-card', s.done && 'is-done', isActive && 'is-active')}>
                          <span className="stage-num">{s.done && !isActive ? <Check size={13} /> : s.num}</span>
                          <strong>{s.title}</strong>
                          <span title={s.sub}>{isActive ? 'En cours…' : s.sub}</span>
                          <Button
                            variant="ghost"
                            size="sm"
                            className="small-btn"
                            disabled={busy || (s.id !== 'preprocess' && !stages.preprocess?.done)}
                            loading={false}
                            onClick={() => runStage(s.id as any)}
                            style={{ paddingLeft: 0, paddingRight: 4, alignSelf: 'flex-start', height: 24 }}
                          >
                            {isActive ? '…' : s.id === 'train' ? (s.done ? 'Continuer' : (stages.train?.epoch ? 'Reprendre' : 'Entraîner')) : s.done ? 'Relancer' : 'Lancer'}
                            <ChevronRight size={12} />
                          </Button>
                        </div>
                      );
                    })}
                  </div>

                  {activeJob && (
                    <div className="job-item" style={{ borderColor: 'rgba(56,189,248,0.35)', background: 'rgba(56,189,248,0.05)' }}>
                      <div className="job-item-head">
                        <span className="job-item-title">
                          <Activity size={14} style={{ verticalAlign: -2, marginRight: 5 }} />
                          {activeJob.title}
                        </span>
                        <Button variant="danger" size="sm" icon={<CircleStop size={14} />} onClick={cancelActiveJob}>
                          Annuler
                        </Button>
                      </div>
                      <ProgressBar value={activeJob.progress} label={<><span>{activeJob.message}</span><span>{Math.round(activeJob.progress * 100)} %</span></>} />
                      {etaInfo && (
                        <div className="row-wrap">
                          <Badge tone="neutral"><Clock size={12} style={{ verticalAlign: -2, marginRight: 4 }} />Écoulé {etaInfo.elapsed}</Badge>
                          <Badge tone="info"><Activity size={12} style={{ verticalAlign: -2, marginRight: 4 }} />Temps restant estimé ~{etaInfo.remaining}</Badge>
                          <Badge tone="violet">{etaInfo.speed}</Badge>
                        </div>
                      )}
                      {job?.logs && job.logs.length > 0 && <LogView lines={job.logs.slice(-14)} maxHeight={150} />}
                    </div>
                  )}
                </div>
              </Card>

              <Card
                title="Jeu de données"
                icon={<ListMusic size={17} />}
                subtitle={`${dataset.length} fichier(s) · ${formatDuration(dataset.reduce((s, d) => s + Number(d.duration || 0), 0))} au total — visez 10 à 30 minutes de voix propre et variée`}
              >
                <div className="stack">
                  {busy && <Notice tone="info">Le dataset est verrouillé pendant qu’une tâche s’exécute sur cette expérience.</Notice>}
                  <div className="row-wrap" style={{ alignItems: 'flex-end' }}>
                    <div style={{ minWidth: 190 }}>
                      <Field label="Locuteur cible">
                        <select className="select" value={uploadSpeaker} onChange={(e) => setUploadSpeaker(parseInt(e.target.value))} disabled={busy}>
                          {(exp.speakers || []).map((sp: any, i: number) => (
                            <option key={i} value={sp.id ?? i}>{sp.name || `Locuteur ${i}`}</option>
                          ))}
                        </select>
                      </Field>
                    </div>
                    {dataset.length > 0 && (
                      <div className="row-wrap" style={{ marginLeft: 'auto' }}>
                        <Badge tone="neutral">WAV / MP3 / FLAC / OGG / M4A…</Badge>
                      </div>
                    )}
                  </div>

                  <FileDrop
                    accept={AUDIO_ACCEPT}
                    multiple
                    files={pendingFiles}
                    disabled={busy || uploading}
                    onFiles={(fs) => setPendingFiles((prev) => [...prev, ...fs])}
                    label="Déposez vos fichiers audio d’entraînement"
                    hint="Plusieurs fichiers acceptés · les formats sont convertis automatiquement en WAV"
                  />
                  {pendingFiles.length > 0 && (
                    <div className="row-wrap">
                      <Button variant="primary" icon={<Upload size={15} />} loading={uploading} onClick={uploadDataset}>
                        Importer {pendingFiles.length} fichier(s) dans l’expérience
                      </Button>
                      <Button variant="ghost" icon={<X size={15} />} disabled={uploading} onClick={() => setPendingFiles([])}>
                        Vider la sélection
                      </Button>
                    </div>
                  )}

                  <div className="row-wrap" style={{ alignItems: 'flex-end' }}>
                    <div style={{ flex: 1, minWidth: 220 }}>
                      <Field label="Importer un dossier local" hint="Chemin absolu sur votre machine ; chaque sous-dossier devient un locuteur (mode récursif)">
                        <input className="input" placeholder="C:\\Users\\moi\\dataset\\voix" value={folderPath} onChange={(e) => setFolderPath(e.target.value)} disabled={busy} />
                      </Field>
                    </div>
                    <Button variant="secondary" icon={<FolderInput size={15} />} disabled={busy || !folderPath.trim()} onClick={importFolder}>
                      Importer le dossier
                    </Button>
                  </div>

                  <div className="divider" />

                  <div>
                    <div className="field-label" style={{ marginBottom: 7 }}>Locuteurs du modèle</div>
                    <div className="row-wrap">
                      {(exp.speakers || []).map((sp: any) => (
                        <span className="file-chip-wrap" key={sp.id}>
                          <Users size={13} />
                          <span className="name">{sp.name} · #{sp.id}</span>
                          {(exp.speakers || []).length > 1 && (
                            <IconButton title="Supprimer ce locuteur" className="is-danger" disabled={busy} onClick={() => removeSpeaker(sp.id)}>
                              <X size={13} />
                            </IconButton>
                          )}
                        </span>
                      ))}
                      <div className="row" style={{ gap: 6 }}>
                        <input className="input" style={{ width: 170, minHeight: 32, padding: '5px 9px' }} placeholder="Nouveau locuteur…" value={newSpeaker} onChange={(e) => setNewSpeaker(e.target.value)} disabled={busy} onKeyDown={(e) => e.key === 'Enter' && addSpeaker()} />
                        <Button variant="soft" size="sm" icon={<UserPlus size={14} />} loading={addingSpeaker} disabled={busy || !newSpeaker.trim()} onClick={addSpeaker}>
                          Ajouter
                        </Button>
                      </div>
                    </div>
                  </div>

                  {dataset.length === 0 ? (
                    <EmptyState icon={<FileAudio size={24} />} title="Dataset vide" description="Ajoutez des enregistrements propres (sans musique ni bruit de fond) pour entraîner votre voix." />
                  ) : (
                    <div className="stack-sm" style={{ maxHeight: 260, overflowY: 'auto' }}>
                      {dataset.map((d) => (
                        <div className="dataset-row" key={d.id}>
                          <FileAudio size={15} style={{ color: 'var(--accent)', flex: '0 0 auto' }} />
                          <div className="main-col">
                            <strong title={d.original_name || d.filename}>{d.original_name || d.filename}</strong>
                            <span>
                              {formatDuration(d.duration)} · {d.sample_rate ? `${d.sample_rate} Hz` : '—'} · {d.channels || 1} canal(aux) · {formatBytes(d.size_bytes)}
                            </span>
                          </div>
                          <Badge tone="violet">{d.speaker_name || `#${d.speaker_id}`}</Badge>
                          <IconButton title="Retirer du dataset" className="is-danger" disabled={busy} onClick={() => removeEntry(d.id)}>
                            <Trash2 size={14} />
                          </IconButton>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </Card>

              <div className="grid-2">
                <Card title="Réglages d’entraînement" icon={<Settings2 size={17} />} subtitle="Appliqués au prochain lancement (les étapes déjà terminées ne sont pas recalculées)">
                  <div className="stack">
                    <div className="form-grid">
                      <Field label="Époques">
                        <input className="input" type="number" min={1} max={5000} value={settings.epochs} disabled={busy} onChange={(e) => setSettings({ ...settings, epochs: Math.max(1, Math.min(5000, parseInt(e.target.value || '1'))) })} />
                      </Field>
                      <Field label="Taille de lot (batch)">
                        <input className="input" type="number" min={1} max={64} value={settings.batch_size} disabled={busy} onChange={(e) => setSettings({ ...settings, batch_size: Math.max(1, Math.min(64, parseInt(e.target.value || '1'))) })} />
                      </Field>
                      <Field label="Sauvegarde tous les N époques">
                        <input className="input" type="number" min={1} max={500} value={settings.save_every} disabled={busy} onChange={(e) => setSettings({ ...settings, save_every: Math.max(1, parseInt(e.target.value || '1')) })} />
                      </Field>
                      <Field label="Méthode F0">
                        <select className="select" value={settings.f0_method} disabled={busy} onChange={(e) => setSettings({ ...settings, f0_method: e.target.value })}>
                          {Object.entries(f0Methods).filter(([, ok]) => ok).map(([k]) => (
                            <option key={k} value={k}>{k.toUpperCase()}</option>
                          ))}
                        </select>
                      </Field>
                      <Field label="Périphérique">
                        <select className="select" value={settings.device} disabled={busy} onChange={(e) => setSettings({ ...settings, device: e.target.value })}>
                          <option value="auto">Automatique</option>
                          <option value="cpu">CPU</option>
                          <option value="cuda">GPU CUDA (si disponible)</option>
                        </select>
                      </Field>
                    </div>
                    <Toggle
                      checked={settings.allow_missing_pretrained}
                      onChange={(v) => setSettings({ ...settings, allow_missing_pretrained: v })}
                      label="Autoriser l’entraînement sans poids pré-entraînés"
                      hint="Déconseillé : convergence beaucoup plus lente et qualité inférieure. Installez plutôt les poids dans Ressources."
                    />
                    <div className="row-wrap">
                      <Button variant="secondary" icon={<Settings2 size={15} />} loading={savingSettings} disabled={busy} onClick={saveSettings}>
                        Enregistrer les réglages
                      </Button>
                      <Button variant="primary" icon={<Zap size={15} />} disabled={busy || !exp.has_dataset} onClick={() => runStage('train')}>
                        {stages.train?.epoch ? 'Reprendre l’entraînement' : 'Entraîner maintenant'}
                      </Button>
                    </div>
                    {exp.version === 'v2' && settings.batch_size > 8 && (
                      <Notice tone="warn">Un batch élevé consomme beaucoup de VRAM/RAM. Réduisez-le en cas d’erreur mémoire.</Notice>
                    )}
                  </div>
                </Card>

                <Card title="Courbes d’entraînement" icon={<Activity size={17} />} subtitle="Pertes GAN, mélodiques et KL — mises à jour en direct">
                  <MetricsChart metrics={exp.metrics || []} />
                  <div className="kv-list" style={{ marginTop: 12 }}>
                    <div className="kv-row"><span>Dernière époque sauvegardée</span><strong>{stages.train?.epoch ?? 0} / {exp.epochs}</strong></div>
                    <div className="kv-row"><span>Segments prétraités</span><strong>{stages.preprocess?.slices ?? 0}</strong></div>
                    <div className="kv-row"><span>Durée audio du dataset</span><strong>{formatDuration(stages.preprocess?.total_duration ?? dataset.reduce((s, d) => s + Number(d.duration || 0), 0))}</strong></div>
                    <div className="kv-row"><span>Index générés</span><strong>{(stages.index?.indexes || []).join(', ') || '—'}</strong></div>
                  </div>
                </Card>
              </div>

              <Card
                title="Journaux"
                icon={<Terminal size={17} />}
                actions={
                  <div className="row-wrap">
                    {LOG_NAMES.map((l) => (
                      <button key={l.id} className={cls('tab', logName === l.id && 'is-active')} onClick={() => setLogName(l.id)} style={{ padding: '5px 10px', fontSize: 12 }}>
                        {l.label}
                      </button>
                    ))}
                    <IconButton title="Rafraîchir le journal" onClick={() => exp && loadLog(exp.id, logName)}>
                      <RefreshCw size={15} className={logLoading ? 'spin' : ''} />
                    </IconButton>
                  </div>
                }
              >
                {logContent ? <LogView lines={logContent.split('\n')} maxHeight={280} /> : <div className="muted small">Aucune entrée pour {logName} pour le moment.</div>}
              </Card>
            </>
          )}
        </div>
      </div>

      {/* Create modal */}
      <Modal
        open={createOpen}
        onClose={() => setCreateOpen(false)}
        title="Nouvelle expérience d’entraînement"
        footer={
          <>
            <Button variant="secondary" onClick={() => setCreateOpen(false)}>Annuler</Button>
            <Button variant="primary" icon={<Plus size={15} />} loading={creating} onClick={createExperiment}>Créer l’expérience</Button>
          </>
        }
      >
        <div className="stack">
          <Field label="Nom de la voix / expérience">
            <input className="input" placeholder="Ex. Ma voix claire, Personnage A…" value={createForm.name} onChange={(e) => setCreateForm({ ...createForm, name: e.target.value })} autoFocus />
          </Field>
          <Field label="Nom du locuteur principal">
            <input className="input" value={createForm.speaker_name} onChange={(e) => setCreateForm({ ...createForm, speaker_name: e.target.value })} />
          </Field>
          <div className="form-grid-3">
            <Field label="Version RVC">
              <select className="select" value={createForm.version} onChange={(e) => setCreateForm({ ...createForm, version: e.target.value })}>
                <option value="v2">v2 (recommandé, 768 dim)</option>
                <option value="v1">v1 (256 dim)</option>
              </select>
            </Field>
            <Field label="Fréquence d’échantillonnage">
              <select className="select" value={createForm.sr} onChange={(e) => setCreateForm({ ...createForm, sr: parseInt(e.target.value) })}>
                {SR_OPTIONS.map((sr) => (<option key={sr} value={sr}>{sr / 1000} kHz</option>))}
              </select>
            </Field>
            <Field label="F0 (hauteur)">
              <select className="select" value={createForm.f0 ? '1' : '0'} onChange={(e) => setCreateForm({ ...createForm, f0: e.target.value === '1' })}>
                <option value="1">Avec F0 (recommandé)</option>
                <option value="0">Sans F0 (voix parlée / rapide)</option>
              </select>
            </Field>
          </div>
          <div className="form-grid-3">
            <Field label="Époques">
              <input className="input" type="number" min={1} max={2000} value={createForm.epochs} onChange={(e) => setCreateForm({ ...createForm, epochs: Math.max(1, parseInt(e.target.value || '1')) })} />
            </Field>
            <Field label="Batch size">
              <input className="input" type="number" min={1} max={32} value={createForm.batch_size} onChange={(e) => setCreateForm({ ...createForm, batch_size: Math.max(1, parseInt(e.target.value || '1')) })} />
            </Field>
            <Field label="Sauvegarde toutes les N époques">
              <input className="input" type="number" min={1} max={2000} value={createForm.save_every} onChange={(e) => setCreateForm({ ...createForm, save_every: Math.max(1, parseInt(e.target.value || '1')) })} />
            </Field>
          </div>
          <Notice tone="info">
            Vous pourrez modifier ces réglages plus tard. L’entraînement nécessite les poids pré-entraînés correspondants (installables depuis Ressources) et au moins quelques minutes d’audio propre.
          </Notice>
        </div>
      </Modal>

      <Modal
        open={deleteOpen}
        onClose={() => setDeleteOpen(false)}
        title="Supprimer l’expérience"
        footer={
          <>
            <Button variant="secondary" onClick={() => setDeleteOpen(false)}>Annuler</Button>
            <Button variant="danger" icon={<Trash2 size={15} />} onClick={deleteExperiment}>Supprimer définitivement</Button>
          </>
        }
      >
        <p>Supprimer <strong>{exp?.name}</strong> effacera son dataset, ses segments, ses checkpoints et ses journaux. Le modèle exporté dans « Modèles » n’est pas supprimé.</p>
      </Modal>
    </div>
  );
}
