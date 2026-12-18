import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom';
import {
  Activity,
  AudioLines,
  AudioWaveform,
  Boxes,
  Cable,
  ChevronRight,
  CircleStop,
  Cpu,
  Disc3,
  FolderOpen,
  GraduationCap,
  LayoutDashboard,
  PackageOpen,
  Radio,
  RefreshCw,
  ScanFace,
  Scissors,
  Settings as SettingsIcon,
  Terminal,
  Wrench,
  X,
} from 'lucide-react';
import { apiGet, cancelJob, errorMessage, getJob, isJobActive, Job } from '../api';
import { Badge, Button, IconButton, LogView, Modal, ProgressBar, cls, formatTimeAgo, useToast } from './ui';

const NAV_SECTIONS = [
  {
    title: 'Studio',
    items: [
      { to: '/', label: 'Tableau de bord', icon: LayoutDashboard, end: true, title: 'Tableau de bord', sub: 'Vue d’ensemble de votre studio vocal' },
      { to: '/convert', label: 'Conversion', icon: AudioLines, title: 'Conversion vocale', sub: 'Transformez un audio ou un lot entier avec un modèle RVC' },
      { to: '/song', label: 'Chanson → RVC', icon: Disc3, title: 'Chanson → RVC', sub: 'Séparation UVR, conversion de la voix et remixage en un clic' },
      { to: '/realtime', label: 'Temps réel', icon: Radio, title: 'Voix en temps réel', sub: 'Micro → voix convertie en flux continu (WebSocket)' },
      { to: '/camera', label: 'Caméra IA', icon: ScanFace, title: 'Caméra Studio — face swap', sub: 'Échangez votre visage en direct à partir d’une seule photo (IA locale)' },
    ],
  },
  {
    title: 'Voix',
    items: [
      { to: '/models', label: 'Modèles', icon: Boxes, title: 'Modèles', sub: 'Gérez vos voix .pth / .onnx, index FAISS et catalogue distant' },
      { to: '/train', label: 'Entraînement', icon: GraduationCap, title: 'Entraînement', sub: 'Créez une voix : dataset → F0 → HuBERT → index → GAN' },
      { to: '/separate', label: 'Séparation', icon: Scissors, title: 'Séparation vocale', sub: 'Séparez chant et instrumental avec les modèles UVR MDX-Net' },
    ],
  },
  {
    title: 'Outils',
    items: [
      { to: '/tools', label: 'Outils audio', icon: Wrench, title: 'Outils audio', sub: 'Découpe, fusion, transposition, normalisation, analyse F0' },
      { to: '/outputs', label: 'Fichiers', icon: FolderOpen, title: 'Fichiers produits', sub: 'Retrouvez, écoutez et nettoyez tous vos résultats' },
    ],
  },
  {
    title: 'Système',
    items: [
      { to: '/resources', label: 'Ressources', icon: PackageOpen, title: 'Ressources & VCClient', sub: 'Poids requis, poids pré-entraînés, releases VCClient' },
      { to: '/virtual-audio', label: 'Voix virtuelle', icon: Cable, title: 'Voix virtuelle — VB-CABLE', sub: 'Installez et configurez le câble audio virtuel pour Discord, OBS et les jeux' },
      { to: '/settings', label: 'Paramètres', icon: SettingsIcon, title: 'Paramètres', sub: 'Périphérique de calcul, formats et informations système' },
    ],
  },
];

interface HealthState {
  online: boolean;
  version?: string;
  device?: string;
  dtype?: string;
  gpus?: number;
}

export default function Layout() {
  const location = useLocation();
  const navigate = useNavigate();
  const toast = useToast();
  const [health, setHealth] = useState<HealthState>({ online: false });
  const [jobs, setJobs] = useState<Job[]>([]);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [detailJobId, setDetailJobId] = useState<string | null>(null);
  const [detailJob, setDetailJob] = useState<Job | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const detailTimer = useRef<number | null>(null);

  const current = useMemo(() => {
    for (const sec of NAV_SECTIONS) {
      for (const item of sec.items) {
        if (item.end ? location.pathname === item.to : location.pathname.startsWith(item.to) && item.to !== '/') {
          return item;
        }
      }
    }
    return { title: 'RVC Studio', sub: '' };
  }, [location.pathname]);

  const refreshHealth = useCallback(async () => {
    try {
      const [h, info] = await Promise.all([apiGet('/api/health'), apiGet('/api/system/info')]);
      setHealth({ online: true, version: h.version, device: info.device, dtype: info.dtype, gpus: info.gpus?.length || 0 });
    } catch {
      setHealth({ online: false });
    }
  }, []);

  const refreshJobs = useCallback(async () => {
    try {
      const data = await apiGet('/api/jobs');
      setJobs((data.jobs || []) as Job[]);
    } catch {
      // ignore when backend offline
    }
  }, []);

  useEffect(() => {
    refreshHealth();
    refreshJobs();
    const t1 = window.setInterval(refreshJobs, 2500);
    const t2 = window.setInterval(refreshHealth, 15000);
    return () => {
      window.clearInterval(t1);
      window.clearInterval(t2);
    };
  }, [refreshHealth, refreshJobs]);

  const activeJobs = jobs.filter((j) => isJobActive(j));
  const recentJobs = useMemo(() => {
    const active = jobs.filter((j) => isJobActive(j));
    const done = jobs.filter((j) => !isJobActive(j)).slice(0, 12);
    return [...active, ...done];
  }, [jobs]);

  const openJobDetail = useCallback(
    async (jobId: string) => {
      setDetailJobId(jobId);
      setDetailLoading(true);
      try {
        const j = await getJob(jobId, 1500);
        setDetailJob(j);
      } catch (err) {
        toast.error(errorMessage(err));
      } finally {
        setDetailLoading(false);
      }
    },
    [toast],
  );

  useEffect(() => {
    if (!detailJobId) {
      if (detailTimer.current) window.clearInterval(detailTimer.current);
      return;
    }
    const poll = async () => {
      try {
        const j = await getJob(detailJobId, 1500);
        setDetailJob(j);
        if (!isJobActive(j) && detailTimer.current) {
          window.clearInterval(detailTimer.current);
          detailTimer.current = null;
          refreshJobs();
        }
      } catch {
        // ignore transient
      }
    };
    poll();
    detailTimer.current = window.setInterval(poll, 800);
    return () => {
      if (detailTimer.current) window.clearInterval(detailTimer.current);
    };
  }, [detailJobId, refreshJobs]);

  const handleCancel = async (id: string) => {
    try {
      await cancelJob(id);
      toast.info('Annulation demandée');
      refreshJobs();
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const detailOpen = detailJobId !== null;
  const statusTone = (s: Job['status']) =>
    s === 'completed' ? 'success' : s === 'failed' ? 'danger' : s === 'cancelled' ? 'warn' : s === 'running' ? 'info' : 'neutral';
  const statusLabel = (s: Job['status']) =>
    s === 'completed' ? 'Terminé' : s === 'failed' ? 'Échec' : s === 'cancelled' ? 'Annulé' : s === 'running' ? 'En cours' : 'En file';

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">
            <AudioWaveform size={22} />
          </div>
          <div>
            <div className="brand-name">RVC Studio</div>
            <div className="brand-sub">Voice Lab · v{health.version || '1.0'}</div>
          </div>
        </div>
        <div className="sidebar-scroll">
          {NAV_SECTIONS.map((section) => (
            <div className="nav-section" key={section.title}>
              <div className="sidebar-section-title">{section.title}</div>
              <nav className="nav">
                {section.items.map((item) => {
                  const Icon = item.icon;
                  return (
                    <NavLink key={item.to} to={item.to} end={(item as any).end} className={({ isActive }) => cls('nav-link', isActive && 'active')}>
                      <Icon size={17} />
                      <span className="nav-label">{item.label}</span>
                      {item.to === '/train' && activeJobs.some((j) => j.type === 'train') && <span className="nav-count">●</span>}
                    </NavLink>
                  );
                })}
              </nav>
            </div>
          ))}
        </div>
        <div className="sidebar-status">
          <div className="status-row">
            <span className={cls('status-dot', !health.online && 'offline', health.online && activeJobs.length > 0 && 'busy')} />
            <strong>{health.online ? 'Moteur Python connecté' : 'Backend hors ligne'}</strong>
          </div>
          <div className="muted small">
            {health.online ? (
              <>
                {health.device === 'cpu' ? 'CPU' : 'GPU'} · {health.dtype || 'float32'}
                {activeJobs.length > 0 ? ` · ${activeJobs.length} tâche(s)` : ' · prêt'}
              </>
            ) : (
              <button className="btn btn-ghost btn-sm" onClick={refreshHealth} style={{ padding: 0, height: 'auto' }}>
                <RefreshCw size={12} /> Réessayer
              </button>
            )}
          </div>
        </div>
      </aside>

      <div className="main">
        <header className="topbar">
          <div className="topbar-title">
            <h1>{current.title}</h1>
            <p>{current.sub}</p>
          </div>
          <div className="topbar-right">
            <span className="chip" title="Périphérique d'inférence actif">
              <Cpu size={14} />
              {health.online ? `${health.device === 'cpu' ? 'CPU' : health.gpus && health.gpus > 0 ? `GPU ×${health.gpus}` : 'GPU'} · ${health.dtype}` : 'Hors ligne'}
            </span>
            <button className="chip chip-btn" onClick={() => setDrawerOpen(true)} title="Tâches en arrière-plan">
              <Activity size={14} />
              Tâches
              {activeJobs.length > 0 && (
                <span className="badge badge-info" style={{ padding: '0 6px', marginLeft: 2 }}>
                  {activeJobs.length}
                </span>
              )}
            </button>
          </div>
        </header>
        <main className="content">
          <Outlet />
        </main>
      </div>

      <Modal open={drawerOpen} onClose={() => setDrawerOpen(false)} title="Tâches en arrière-plan" wide>
        {recentJobs.length === 0 ? (
          <div className="muted">Aucune tâche pour le moment. Les conversions, entraînements, exports et téléchargements apparaîtront ici.</div>
        ) : (
          <div className="job-drawer">
            {recentJobs.map((j) => (
              <div className="job-item" key={j.id}>
                <div className="job-item-head">
                  <span className="job-item-title">{j.title}</span>
                  <div className="row" style={{ gap: 6 }}>
                    <Badge tone={statusTone(j.status) as any} dot={isJobActive(j)}>
                      {statusLabel(j.status)}
                    </Badge>
                    {isJobActive(j) && (
                      <IconButton title="Annuler" className="is-danger" onClick={() => handleCancel(j.id)}>
                        <CircleStop size={16} />
                      </IconButton>
                    )}
                    <IconButton title="Voir les détails et le journal" onClick={() => openJobDetail(j.id)}>
                      <Terminal size={16} />
                    </IconButton>
                  </div>
                </div>
                {isJobActive(j) && <ProgressBar value={j.progress} tone={j.status === 'running' ? 'accent' : 'warn'} />}
                <div className="job-item-msg">
                  {j.status === 'failed' ? j.error : j.message || '—'} · {formatTimeAgo(j.created_at)}
                </div>
                {j.error && j.status === 'failed' && (
                  <div className="small" style={{ color: 'var(--danger)' }}>
                    {j.error}
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </Modal>

      <Modal
        open={detailOpen}
        onClose={() => {
          setDetailJobId(null);
          setDetailJob(null);
        }}
        title={detailJob?.title || 'Détail de la tâche'}
        wide
        footer={
          <>
            {detailJob && isJobActive(detailJob) && (
              <Button variant="danger" icon={<CircleStop size={15} />} onClick={() => handleCancel(detailJob.id)}>
                Annuler la tâche
              </Button>
            )}
            <Button variant="secondary" onClick={() => setDetailJobId(null)}>
              Fermer
            </Button>
          </>
        }
      >
        {detailLoading && !detailJob ? (
          <div className="muted">Chargement…</div>
        ) : detailJob ? (
          <>
            <div className="row-wrap">
              <Badge tone={statusTone(detailJob.status) as any} dot={isJobActive(detailJob)}>
                {statusLabel(detailJob.status)}
              </Badge>
              <span className="muted small">Type : {detailJob.type}</span>
              <span className="muted small">Créée {formatTimeAgo(detailJob.created_at)}</span>
            </div>
            {(isJobActive(detailJob) || detailJob.progress > 0) && (
              <ProgressBar value={detailJob.progress} label={<><span>{detailJob.message}</span><span>{Math.round(detailJob.progress * 100)} %</span></>} tone={detailJob.status === 'failed' ? 'danger' : detailJob.status === 'completed' ? 'success' : 'accent'} />
            )}
            {detailJob.error && (
              <div className="notice notice-danger">
                <span>{detailJob.error}</span>
              </div>
            )}
            <div>
              <div className="field-label" style={{ marginBottom: 6 }}>
                Journal d’exécution
              </div>
              <LogView lines={detailJob.logs || []} maxHeight={340} />
            </div>
          </>
        ) : (
          <div className="muted">Tâche introuvable.</div>
        )}
      </Modal>
    </div>
  );
}
