import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowUpRight,
  Check,
  CircleStop,
  CloudDownload,
  Cpu,
  ExternalLink,
  FolderGit2,
  Globe,
  HardDriveDownload,
  Info,
  PackageCheck,
  PackageOpen,
  RefreshCw,
  Scissors,
  ShieldCheck,
  Sparkles,
  Waves,
} from 'lucide-react';
import { apiGet, apiPost, cancelJob, errorMessage, isJobActive, Job, watchJob } from '../api';
import {
  Badge,
  Button,
  Card,
  Collapse,
  IconButton,
  LogView,
  Notice,
  ProgressBar,
  Spinner,
  cls,
  formatBytes,
  useToast,
} from '../components/ui';

const LINKS = [
  {
    title: 'VCClient — Releases',
    desc: 'Téléchargez l’application originale (Windows / macOS / Linux) et consultez les notes de version de w-okada.',
    url: 'https://github.com/w-okada/voice-changer/releases',
    icon: <Globe size={16} />,
  },
  {
    title: 'VCClient — Dépôt Hugging Face',
    desc: 'Page d’origine wok000/vcclient000 et modèles de voix au format ONNX / RVC du catalogue distant.',
    url: 'https://huggingface.co/wok000/vcclient000',
    icon: <Sparkles size={16} />,
  },
  {
    title: 'RVC WebUI — GitHub',
    desc: 'Projet Retrieval-based-Voice-Conversion-WebUI : architecture, entraînement et documentation de référence.',
    url: 'https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI',
    icon: <FolderGit2 size={16} />,
  },
];

export default function Resources() {
  const toast = useToast();
  const [assets, setAssets] = useState<any[]>([]);
  const [sepModels, setSepModels] = useState<any[]>([]);
  const [info, setInfo] = useState<any>(null);
  const [deps, setDeps] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [job, setJob] = useState<Job | null>(null);
  const [activeAsset, setActiveAsset] = useState<string | null>(null);
  const abortRef = useRef<{ aborted: boolean } | null>(null);

  const load = useCallback(async (silent = false) => {
    if (silent) setRefreshing(true);
    try {
      const [a, m, i, d] = await Promise.all([apiGet('/api/assets'), apiGet('/api/separator/models'), apiGet('/api/system/info'), apiGet('/api/deps')]);
      setAssets(a.assets || []);
      setSepModels(m.models || []);
      setInfo(i);
      setDeps(d.deps || []);
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, [toast]);

  useEffect(() => {
    load();
    return () => {
      if (abortRef.current) abortRef.current.aborted = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const active = isJobActive(job);

  const install = async (assetId: string, label: string) => {
    try {
      const res = await apiPost(`/api/assets/${encodeURIComponent(assetId)}/download`, {});
      setActiveAsset(assetId);
      setJob(res.job);
      const controller = { aborted: false };
      abortRef.current = controller;
      const final = await watchJob(res.job.id, (j) => setJob(j), { interval: 900, logs: 300, signal: controller });
      if (controller.aborted) return;
      setJob(final);
      setActiveAsset(null);
      if (final.status === 'completed') toast.success(`${label} installé`);
      else if (final.status === 'failed') toast.error(final.error || 'Le téléchargement a échoué');
      await load(true);
    } catch (err) {
      setActiveAsset(null);
      toast.error(errorMessage(err));
    }
  };

  const cancel = async () => {
    if (!job) return;
    try {
      await cancelJob(job.id);
      toast.info('Annulation demandée');
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const installDeps = async (feature: string, label: string) => {
    try {
      const res = await apiPost('/api/deps/install', { features: [feature] });
      setActiveAsset(`dep:${feature}`);
      setJob(res.job);
      const controller = { aborted: false };
      abortRef.current = controller;
      const final = await watchJob(res.job.id, (j) => setJob(j), { interval: 900, logs: 300, signal: controller });
      if (controller.aborted) return;
      setJob(final);
      if (final.status === 'completed') toast.success(`${label} : dépendances installées`);
      else if (final.status === 'failed') toast.error(final.error || 'Installation impossible');
      setActiveAsset(null);
      await load(true);
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  if (loading) {
    return (
      <div className="page-stack">
        <Card><Spinner label="Vérification des ressources…" /></Card>
      </div>
    );
  }

  const baseAssets = assets.filter((a) => a.category === 'Base');
  const trainAssets = assets.filter((a) => a.category === 'Entraînement');
  const sepAsset = assets.find((a) => a.category === 'Séparation');

  const renderAsset = (a: any) => {
    const isBusy = active && activeAsset === a.id;
    return (
      <div className="resource-card" key={a.id}>
        <div className="resource-head">
          <div className="resource-icon" style={{ background: a.installed ? 'rgba(45,212,191,0.12)' : 'rgba(251,191,36,0.1)', color: a.installed ? 'var(--accent)' : 'var(--warn)' }}>
            {a.installed ? <Check size={20} /> : <HardDriveDownload size={20} />}
          </div>
          <div className="main-col" style={{ flex: 1, minWidth: 0 }}>
            <div className="row-wrap" style={{ gap: 7 }}>
              <strong>{a.label}</strong>
              {a.required && <Badge tone="danger">Requis</Badge>}
            </div>
            <p className="muted small" style={{ margin: '4px 0 0' }}>{a.description}</p>
            <div className="row-wrap" style={{ marginTop: 7 }}>
              <Badge tone={a.installed ? 'success' : a.installed_files > 0 ? 'warn' : 'neutral'} dot={a.installed}>
                {a.installed ? 'Installé' : a.installed_files > 0 ? `Partiel ${a.installed_files}/${a.total_files}` : 'Non installé'}
              </Badge>
              <Badge tone="neutral">{a.installed_files}/{a.total_files} fichiers</Badge>
              {a.size_bytes > 0 && <Badge tone="neutral">{formatBytes(a.size_bytes)} sur disque</Badge>}
            </div>
          </div>
          <Button
            variant={a.installed ? 'secondary' : 'primary'}
            icon={<CloudDownload size={15} />}
            loading={isBusy}
            disabled={active && !isBusy}
            onClick={() => install(a.id, a.label)}
          >
            {isBusy ? 'Téléchargement…' : a.installed ? 'Vérifier / réparer' : 'Installer'}
          </Button>
        </div>
        <Collapse title={`Détail des fichiers (${a.total_files})`}>
          <div className="file-status-list">
            {a.files.map((f: any) => (
              <div className="file-status-row" key={f.path}>
                <span className={cls('dot', f.installed ? 'is-ok' : 'is-missing')} />
                <span className="mono" style={{ minWidth: 160 }}>{f.label}</span>
                <span className="muted small" style={{ flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={f.path}>{f.path}</span>
                <span className="small">{f.installed ? formatBytes(f.size_bytes) : 'absent'}</span>
              </div>
            ))}
          </div>
        </Collapse>
      </div>
    );
  };

  return (
    <div className="page-stack">
      <div className="toolbar">
        <Notice tone="info" style={{ margin: 0, flex: 1 }}>
          Les modèles et poids sont stockés localement dans <span className="mono">assets/</span> et ne sont pas versionnés. Téléchargez-les depuis les dépôts officiels Hugging Face.
        </Notice>
        <Button variant="secondary" icon={<RefreshCw size={15} />} loading={refreshing} onClick={() => load(true)}>
          Actualiser
        </Button>
      </div>

      {job && (
        <Card
          title={job.title}
          icon={<CloudDownload size={17} />}
          actions={active ? <Button variant="danger" size="sm" icon={<CircleStop size={14} />} onClick={cancel}>Annuler</Button> : undefined}
        >
          <div className="stack">
            <div className="row-wrap">
              <Badge tone={job.status === 'completed' ? 'success' : job.status === 'failed' ? 'danger' : job.status === 'cancelled' ? 'warn' : 'info'} dot={active}>
                {job.status === 'completed' ? 'Terminé' : job.status === 'failed' ? 'Échec' : job.status === 'cancelled' ? 'Annulé' : job.status === 'running' ? 'En cours' : 'En file'}
              </Badge>
              <span className="muted small">{job.message || 'Préparation…'}</span>
            </div>
            {(active || job.status === 'failed') && (
              <ProgressBar value={job.progress} label={<><span>{job.message}</span><span>{Math.round(job.progress * 100)} %</span></>} tone={job.status === 'failed' ? 'danger' : 'accent'} />
            )}
            {job.error && job.status === 'failed' && <Notice tone="danger">{job.error}</Notice>}
            {job.logs && job.logs.length > 0 && <LogView lines={job.logs.slice(-80)} maxHeight={190} />}
          </div>
        </Card>
      )}

      <Card
        title="Dépendances par fonctionnalité"
        icon={<Cpu size={17} />}
        subtitle="Vérifiées automatiquement à chaque lancement. Chaque paquet n’est installé que lorsque la fonctionnalité correspondante en a besoin."
      >
        <div className="dep-grid">
          {deps.map((d) => {
            const busyDep = active && activeAsset === `dep:${d.id}`;
            return (
              <div className={cls('dep-card', !d.installed && !d.optional && 'is-missing')} key={d.id}>
                <div className="card-icon" style={{ width: 36, height: 36, display: 'grid', placeItems: 'center', flex: '0 0 auto', color: d.installed ? 'var(--accent)' : 'var(--warn)' }}>
                  {d.installed ? <Check size={17} /> : <CloudDownload size={17} />}
                </div>
                <div className="main-col" style={{ flex: 1, minWidth: 0 }}>
                  <div className="row-wrap" style={{ gap: 5 }}>
                    <strong style={{ fontSize: 13 }}>{d.label}</strong>
                    {d.optional && <Badge tone="neutral">Optionnel</Badge>}
                  </div>
                  <span className="muted small" style={{ fontSize: 11.5 }}>{d.installed ? 'Installé' : `Manquant : ${d.missing.join(', ')}`}</span>
                </div>
                {!d.installed && (
                  <Button
                    variant="soft"
                    size="sm"
                    icon={<CloudDownload size={13} />}
                    loading={busyDep}
                    disabled={active && !busyDep}
                    onClick={() => { setActiveAsset(`dep:${d.id}`); installDeps(d.id, d.label); }}
                  >
                    Installer
                  </Button>
                )}
              </div>
            );
          })}
        </div>
        <div className="muted small" style={{ marginTop: 10 }}>
          Les paquets sont installés dans l’environnement Python du projet (<span className="mono">.venv</span>) via pip, uniquement à la demande. Les fonctionnalités optionnelles (CREPE, FCPE) utilisent un repli automatique si elles ne sont pas installées.
        </div>
      </Card>

      <Card
        title="Ressources de base"
        icon={<ShieldCheck size={17} />}
        subtitle="Indispensables au fonctionnement de tous les modèles RVC (conversion, entraînement, temps réel)"
      >
        <div className="resource-grid">
          {baseAssets.map(renderAsset)}
        </div>
      </Card>

      <Card
        title="Poids pré-entraînés (entraînement)"
        icon={<PackageCheck size={17} />}
        subtitle="Accélèrent et stabilisent l’entraînement de nouvelles voix. Téléchargez au minimum la version et la fréquence voulues."
      >
        <div className="resource-grid">
          {trainAssets.map(renderAsset)}
        </div>
        <Notice tone="warn" style={{ marginTop: 12 }}>
          Taille totale : environ 1,2 Go pour les deux versions. Les poids <span className="mono">f0G40k.pth</span> / <span className="mono">f0D40k.pth</span> sont nécessaires pour entraîner en 40 kHz avec F0. Sans eux, activez l’option « sans pré-entraîné » dans l’onglet Entraînement (qualité moindre).
        </Notice>
      </Card>

      <Card
        title="Séparation vocale (UVR MDX-Net)"
        icon={<Scissors size={17} />}
        subtitle="Modèles ONNX utilisés par l’onglet Séparation. Chaque modèle est téléchargé à la première utilisation."
      >
        <div className="stack-sm">
          {sepAsset && renderAsset(sepAsset)}
          <div className="resource-grid" style={{ marginTop: 6 }}>
            {sepModels.map((m) => (
              <div className="resource-card" key={m.filename} style={{ padding: 14 }}>
                <div className="resource-head" style={{ marginBottom: 0 }}>
                  <div className="resource-icon" style={{ background: m.installed ? 'rgba(45,212,191,0.12)' : 'rgba(148,163,184,0.1)', color: m.installed ? 'var(--accent)' : 'var(--text-soft)' }}>
                    <Waves size={18} />
                  </div>
                  <div className="main-col" style={{ flex: 1, minWidth: 0 }}>
                    <strong>{m.label}</strong>
                    <span className="muted small">{m.description}</span>
                    <div className="row-wrap" style={{ marginTop: 6 }}>
                      <Badge tone={m.installed ? 'success' : 'neutral'} dot={m.installed}>
                        {m.installed ? `Installé · ${formatBytes(m.size_bytes)}` : 'Téléchargé à l’usage'}
                      </Badge>
                      {m.default && <Badge tone="info">Recommandé</Badge>}
                    </div>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </Card>

      <div className="grid-2">
        <Card title="Modèles de voix VCClient" icon={<Sparkles size={17} />} subtitle="Catalogue officiel wok000/vcclient_model (RVC .pth, .onnx et index .index)">
          <p className="muted small" style={{ marginTop: 0 }}>
            Parcourez et installez en un clic les voix publiées sur Hugging Face : modèles RVC v1/v2, exports ONNX et index FAISS associés. Les poids sont enregistrés dans <span className="mono">assets/weights</span>, <span className="mono">assets/onnx</span> et <span className="mono">assets/indices</span>.
          </p>
          <Link to="/models?tab=remote" className="btn btn-primary">
            <CloudDownload size={15} /> Ouvrir le catalogue distant
          </Link>
        </Card>

        <Card title="À propos des projets d’origine" icon={<Info size={17} />} subtitle="RVC Studio réimplémente librement les fonctionnalités de VCClient et RVC WebUI">
          <div className="stack-sm">
            {LINKS.map((l) => (
              <a key={l.url} href={l.url} target="_blank" rel="noreferrer" className="resource-link">
                <span className="card-icon" style={{ width: 34, height: 34, flex: '0 0 auto' }}>{l.icon}</span>
                <span className="main-col" style={{ flex: 1 }}>
                  <strong>{l.title} <ArrowUpRight size={13} style={{ verticalAlign: -1 }} /></strong>
                  <span>{l.desc}</span>
                </span>
              </a>
            ))}
            <div className="muted small" style={{ marginTop: 4 }}>
              Limites : le moteur Beatrice v2 (propriétaire, utilisé par VCClient) n’est pas inclus ; le temps réel utilise ici le pipeline RVC. Sans GPU NVIDIA, la conversion temps réel peut être plus lente que le temps réel.
            </div>
          </div>
        </Card>
      </div>
    </div>
  );
}
