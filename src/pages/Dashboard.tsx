import React, { useEffect, useMemo, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  Activity,
  ArrowRight,
  AudioLines,
  Boxes,
  Cpu,
  Database,
  FolderOpen,
  GraduationCap,
  HardDrive,
  MemoryStick,
  PackageOpen,
  Radio,
  RefreshCw,
  Scissors,
  Sparkles,
  Wrench,
  Zap,
} from 'lucide-react';
import { apiGet, errorMessage, isJobActive, Job } from '../api';
import { Badge, Button, Card, EmptyState, ProgressBar, Spinner, cls, formatBytes, formatTimeAgo, useToast } from '../components/ui';

export default function Dashboard() {
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const toast = useToast();
  const navigate = useNavigate();

  const load = async (silent = false) => {
    if (!silent) setLoading(true);
    else setRefreshing(true);
    try {
      const res = await apiGet('/api/dashboard');
      setData(res);
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  };

  useEffect(() => {
    load();
    const t = window.setInterval(() => load(true), 6000);
    return () => window.clearInterval(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  if (loading && !data) {
    return (
      <div className="page-stack">
        <div className="hero-card">
          <Spinner label="Chargement du tableau de bord…" />
        </div>
      </div>
    );
  }
  if (!data) {
    return (
      <EmptyState
        icon={<RefreshCw size={24} />}
        title="Impossible de joindre le moteur"
        description="Le backend Python ne répond pas. Vérifiez qu’il est démarré, puis réessayez."
        action={<Button variant="primary" onClick={() => load()} icon={<RefreshCw size={15} />}>Réessayer</Button>}
      />
    );
  }

  const sys = data.system || {};
  const models = data.models || {};
  const assets: any[] = data.assets || [];
  const missing = data.missing_required_assets || [];
  const requiredAssets = assets.filter((a) => a.required);
  const assetsReady = requiredAssets.filter((a) => a.installed).length;
  const experiments = data.experiments?.items || [];
  const activeJobs: Job[] = data.jobs?.active || [];
  const recentOutputs = data.outputs?.recent || [];
  const gpu = sys.gpus && sys.gpus.length > 0 ? `${sys.gpus[0].name} · ${sys.gpus[0].memory_total_gb} Go` : 'Aucun GPU CUDA détecté';
  const ramUsedPct = sys.ram_total_gb ? Math.max(0, Math.min(1, (sys.ram_total_gb - sys.ram_available_gb) / sys.ram_total_gb)) : 0;

  return (
    <div className="page-stack">
      <section className="hero-card">
        <div className="row-wrap" style={{ marginBottom: 10 }}>
          <Badge tone="info" dot>
            Moteur RVC prêt
          </Badge>
          <Badge tone="neutral">{sys.device === 'cpu' ? 'Inférence CPU' : 'Inférence GPU'} · {sys.dtype}</Badge>
          <Badge tone="violet">v{sys.version}</Badge>
        </div>
        <h2>Votre studio vocal, entièrement en local.</h2>
        <p>
          Convertissez n’importe quelle voix avec vos modèles RVC v1/v2, entraînez de nouvelles voix de A à Z, séparez chant et instrumental,
          exportez en ONNX compatible VCClient et parlez en temps réel — le tout propulsé par un backend Python et une interface Rust/Tauri.
        </p>
        <div className="hero-actions">
          <Button variant="primary" size="lg" icon={<AudioLines size={17} />} onClick={() => navigate('/convert')}>
            Convertir un audio
          </Button>
          <Button variant="secondary" size="lg" icon={<GraduationCap size={17} />} onClick={() => navigate('/train')}>
            Entraîner une voix
          </Button>
          <Button variant="secondary" size="lg" icon={<Radio size={17} />} onClick={() => navigate('/realtime')}>
            Temps réel
          </Button>
        </div>
      </section>

      {missing.length > 0 && (
        <div className="notice notice-warn">
          <PackageOpen size={18} />
          <div style={{ flex: 1 }}>
            <strong>Ressources de base manquantes :</strong> {missing.map((m: any) => m.label).join(', ')}. La conversion et l’entraînement peuvent échouer
            tant que ces fichiers ne sont pas installés.
          </div>
          <Button variant="soft" size="sm" onClick={() => navigate('/resources')}>
            Installer
          </Button>
        </div>
      )}

      <div className="stat-grid">
        <div className="stat-card">
          <div className="stat-head">
            <span>Modèles disponibles</span>
            <Boxes size={17} />
          </div>
          <div className="stat-value">{models.total ?? 0}</div>
          <div className="stat-sub">
            {models.stats?.pth ?? 0} PyTorch · {models.stats?.onnx ?? 0} ONNX · {models.stats?.indices ?? 0} index
          </div>
          <Button variant="ghost" size="sm" style={{ alignSelf: 'flex-start', paddingLeft: 0 }} onClick={() => navigate('/models')}>
            Gérer les modèles <ArrowRight size={14} />
          </Button>
        </div>
        <div className="stat-card">
          <div className="stat-head">
            <span>Entraînements</span>
            <GraduationCap size={17} />
          </div>
          <div className="stat-value">{data.experiments?.total ?? 0}</div>
          <div className="stat-sub">expériences vocales enregistrées</div>
          <Button variant="ghost" size="sm" style={{ alignSelf: 'flex-start', paddingLeft: 0 }} onClick={() => navigate('/train')}>
            Ouvrir l’entraînement <ArrowRight size={14} />
          </Button>
        </div>
        <div className="stat-card">
          <div className="stat-head">
            <span>Ressources de base</span>
            <Database size={17} />
          </div>
          <div className="stat-value">
            {assetsReady}/{requiredAssets.length}
          </div>
          <div className="stat-sub">HuBERT et RMVPE {assetsReady === requiredAssets.length ? 'installés' : 'à installer'}</div>
          <Button variant="ghost" size="sm" style={{ alignSelf: 'flex-start', paddingLeft: 0 }} onClick={() => navigate('/resources')}>
            Voir les ressources <ArrowRight size={14} />
          </Button>
        </div>
        <div className="stat-card">
          <div className="stat-head">
            <span>Mémoire & disque</span>
            <MemoryStick size={17} />
          </div>
          <div className="stat-value">{sys.ram_available_gb} <span style={{ fontSize: 13, fontWeight: 500, color: 'var(--muted)' }}>/ {sys.ram_total_gb} Go libres</span></div>
          <div className="meter">
            <div style={{ width: `${Math.round(ramUsedPct * 100)}%` }} />
          </div>
          <div className="stat-sub">{sys.disk_free_gb} Go d’espace disque libre</div>
        </div>
      </div>

      {activeJobs.length > 0 && (
        <Card title="Tâches en cours" icon={<Activity size={17} />} subtitle="Elles continuent en arrière-plan même si vous changez de page.">
          <div className="stack-sm">
            {activeJobs.map((j) => (
              <div key={j.id} className="job-item">
                <div className="job-item-head">
                  <span className="job-item-title">{j.title}</span>
                  <Badge tone="info" dot>
                    {j.status === 'running' ? 'En cours' : 'En file'}
                  </Badge>
                </div>
                <ProgressBar value={j.progress} label={<><span>{j.message}</span><span>{Math.round(j.progress * 100)} %</span></>} />
              </div>
            ))}
          </div>
        </Card>
      )}

      <div className="grid-2">
        <Card
          title="Voix récentes"
          icon={<Sparkles size={17} />}
          subtitle="Vos derniers modèles prêts à convertir"
          actions={
            <Button variant="ghost" size="sm" onClick={() => navigate('/models')}>
              Tout voir
            </Button>
          }
        >
          {models.items && models.items.length > 0 ? (
            <div>
              {models.items.map((m: any) => (
                <div className="list-row" key={m.id}>
                  <div className={cls('model-avatar', m.kind === 'onnx' ? 'onnx' : m.version === 'v1' ? 'v1' : '')} style={{ width: 34, height: 34, fontSize: 13 }}>
                    {(m.display_name || m.id).slice(0, 1).toUpperCase()}
                  </div>
                  <div className="main-col">
                    <strong title={m.display_name}>{m.display_name}</strong>
                    <span>
                      {m.version || '—'} · {m.sr ? `${m.sr / 1000} kHz` : '—'} · {m.f0 ? 'F0' : 'sans F0'} · {m.kind.toUpperCase()}
                    </span>
                  </div>
                  <Button variant="soft" size="sm" onClick={() => navigate(`/convert?model=${encodeURIComponent(m.id)}`)}>
                    Convertir
                  </Button>
                </div>
              ))}
            </div>
          ) : (
            <EmptyState
              icon={<Boxes size={22} />}
              title="Aucun modèle installé"
              description="Importez un fichier .pth/.onnx, téléchargez une voix depuis le catalogue VCClient, ou entraînez votre propre modèle."
              action={
                <Button variant="primary" size="sm" onClick={() => navigate('/models')}>
                  Ajouter un modèle
                </Button>
              }
            />
          )}
        </Card>

        <Card
          title="Système"
          icon={<Cpu size={17} />}
          subtitle="Ressources de calcul détectées"
        >
          <div className="kv-list">
            <div className="kv-row"><span>Périphérique actif</span><strong>{sys.device === 'cpu' ? `CPU (${sys.cpu_count} cœurs)` : sys.device}</strong></div>
            <div className="kv-row"><span>Précision</span><strong>{sys.dtype}</strong></div>
            <div className="kv-row"><span>GPU</span><strong>{gpu}</strong></div>
            <div className="kv-row"><span>PyTorch</span><strong>{sys.torch}</strong></div>
            <div className="kv-row"><span>ONNX Runtime</span><strong>{(sys.onnx_providers || []).join(', ') || '—'}</strong></div>
            <div className="kv-row"><span>RAM disponible</span><strong>{sys.ram_available_gb} Go / {sys.ram_total_gb} Go</strong></div>
            <div className="kv-row"><span>Disque libre</span><strong>{sys.disk_free_gb} Go</strong></div>
          </div>
          <div className="row-wrap" style={{ marginTop: 12 }}>
            <Badge tone={sys.cuda_available ? 'success' : 'neutral'}>{sys.cuda_available ? 'CUDA disponible' : 'CUDA indisponible'}</Badge>
            {(data.f0_methods ? Object.entries(data.f0_methods).filter(([, ok]) => ok).map(([name]) => name) : []).map((name: any) => (
              <Badge key={name} tone="info">
                F0 {String(name).toUpperCase()}
              </Badge>
            ))}
          </div>
          {sys.device === 'cpu' && (
            <div className="notice notice-info" style={{ marginTop: 12 }}>
              <Zap size={17} />
              <div>
                Vous êtes sur CPU : la conversion fonctionne mais reste lente (plusieurs fois la durée de l’audio). Un GPU NVIDIA CUDA accélère fortement la conversion et le temps réel.
              </div>
            </div>
          )}
        </Card>
      </div>

      <Card title="Raccourcis" icon={<HardDrive size={17} />}>
        <div className="quick-grid">
          {[
            { to: '/convert', icon: AudioLines, title: 'Conversion simple & lot', sub: 'Voix, pitch, index, formant, RMS' },
            { to: '/train', icon: GraduationCap, title: 'Entraînement complet', sub: 'Dataset, F0, HuBERT, GAN, export' },
            { to: '/realtime', icon: Radio, title: 'Temps réel', sub: 'Micro → voix convertie en direct' },
            { to: '/separate', icon: Scissors, title: 'Séparation UVR', sub: 'Voix / instrumental (MDX-Net)' },
            { to: '/tools', icon: Wrench, title: 'Outils audio', sub: 'Découpe, fusion, pitch, F0' },
            { to: '/models', icon: Boxes, title: 'Modèles & ONNX', sub: 'Export VCClient, fusion, extraction' },
          ].map((q) => {
            const Icon = q.icon;
            return (
              <Link className="quick-link" to={q.to} key={q.to}>
                <span className="icon">
                  <Icon size={17} />
                </span>
                <div>
                  <strong>{q.title}</strong>
                  <span>{q.sub}</span>
                </div>
              </Link>
            );
          })}
        </div>
      </Card>

      <div className="grid-2">
        <Card
          title="Derniers fichiers"
          icon={<FolderOpen size={17} />}
          subtitle="Conversions, séparations et outils"
          actions={
            <Button variant="ghost" size="sm" onClick={() => navigate('/outputs')}>
              Tout voir
            </Button>
          }
        >
          {recentOutputs.length > 0 ? (
            <div>
              {recentOutputs.map((f: any) => (
                <div className="list-row" key={f.rel_path}>
                  <span className="audio-icon" style={{ width: 32, height: 32 }}>
                    <AudioLines size={15} />
                  </span>
                  <div className="main-col">
                    <strong title={f.name}>{f.name}</strong>
                    <span>
                      {f.category} · {formatBytes(f.size_bytes)} · {formatTimeAgo(f.modified_at)}
                    </span>
                  </div>
                  <a className="btn btn-ghost btn-sm" href={`/files/${f.rel_path.split('/').map(encodeURIComponent).join('/')}`} target="_blank" rel="noreferrer">
                    Ouvrir
                  </a>
                </div>
              ))}
            </div>
          ) : (
            <EmptyState
              icon={<FolderOpen size={22} />}
              title="Aucun fichier produit"
              description="Vos conversions et traitements audio apparaîtront ici automatiquement."
              action={
                <Button variant="primary" size="sm" onClick={() => navigate('/convert')}>
                  Lancer une conversion
                </Button>
              }
            />
          )}
        </Card>

        <Card
          title="Expériences d’entraînement"
          icon={<GraduationCap size={17} />}
          subtitle="Reprenez un entraînement là où il s’est arrêté"
          actions={
            <Button variant="ghost" size="sm" onClick={() => navigate('/train')}>
              Ouvrir
            </Button>
          }
        >
          {experiments.length > 0 ? (
            <div>
              {experiments.map((e: any) => (
                <div className="list-row" key={e.id}>
                  <span className="card-icon" style={{ width: 32, height: 32 }}>
                    <GraduationCap size={15} />
                  </span>
                  <div className="main-col">
                    <strong title={e.name}>{e.name}</strong>
                    <span>
                      {e.version?.toUpperCase()} · {e.sr ? `${e.sr / 1000} kHz` : ''} · époque {e.stages?.train?.epoch ?? 0}/{e.epochs ?? '—'}
                    </span>
                  </div>
                  <Badge tone={e.stages?.train?.done ? 'success' : 'neutral'}>
                    {e.stages?.train?.done ? 'Terminé' : `${e.dataset_count ?? e.dataset_files ?? 0} fichiers`}
                  </Badge>
                  <Button variant="ghost" size="sm" onClick={() => navigate(`/train?exp=${encodeURIComponent(e.id)}`)}>
                    Ouvrir
                  </Button>
                </div>
              ))}
            </div>
          ) : (
            <EmptyState
              icon={<GraduationCap size={22} />}
              title="Aucune expérience"
              description="Créez une expérience, importez quelques minutes de voix propre, puis lancez l’entraînement complet."
              action={
                <Button variant="primary" size="sm" onClick={() => navigate('/train')}>
                  Créer une expérience
                </Button>
              }
            />
          )}
        </Card>
      </div>
    </div>
  );
}
