import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Cable,
  CircleStop,
  Download,
  ExternalLink,
  Info,
  MonitorSpeaker,
  Radio,
  RefreshCw,
  ShieldAlert,
  Volume2,
  Waves,
} from 'lucide-react';
import { apiGet, apiPost, cancelJob, errorMessage, isJobActive, Job, watchJob } from '../api';
import {
  Badge,
  Button,
  Card,
  EmptyState,
  LogView,
  Notice,
  ProgressBar,
  Spinner,
  cls,
  formatBytes,
  useToast,
} from '../components/ui';

export default function VirtualAudio() {
  const toast = useToast();
  const [status, setStatus] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [job, setJob] = useState<Job | null>(null);
  const abortRef = useRef<{ aborted: boolean } | null>(null);

  const load = useCallback(async (silent = false) => {
    if (silent) setRefreshing(true);
    try {
      const res = await apiGet('/api/virtual-audio/status');
      setStatus(res);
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
  const deviceCount = status?.devices?.length || 0;

  const install = async () => {
    try {
      const res = await apiPost('/api/virtual-audio/install', {});
      setJob(res.job);
      const controller = { aborted: false };
      abortRef.current = controller;
      const final = await watchJob(res.job.id, (j) => setJob(j), { interval: 900, logs: 400, signal: controller });
      if (controller.aborted) return;
      setJob(final);
      if (final.status === 'completed') toast.success('Installation de VB-CABLE terminée');
      else if (final.status === 'failed') toast.error(final.error || 'Installation interrompue');
      await load(true);
    } catch (err) {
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

  if (loading) {
    return (
      <div className="page-stack">
        <Card><Spinner label="Analyse des périphériques audio…" /></Card>
      </div>
    );
  }

  if (!status) {
    return (
      <div className="page-stack">
        <Card><EmptyState icon={<ShieldAlert size={24} />} title="Périphériques indisponibles" description="Impossible de lire la configuration audio." action={<Button variant="primary" onClick={() => load()}>Réessayer</Button>} /></Card>
      </div>
    );
  }

  const windows = !!status.windows;
  const installed = !!status.installed;

  return (
    <div className="page-stack">
      <Card
        title="Voix virtuelle — VB-CABLE"
        icon={<Cable size={17} />}
        subtitle="Transformez votre micro en une sortie audio virtuelle utilisable par Discord, OBS, les jeux et tous vos logiciels."
        actions={<Button variant="secondary" icon={<RefreshCw size={15} />} loading={refreshing} onClick={() => load(true)}>Actualiser</Button>}
      >
        <div className="stack">
          <div className="row-wrap" style={{ gap: 10, alignItems: 'stretch' }}>
            <div className="va-tip" style={{ flex: '1 1 280px', display: 'flex', gap: 12, alignItems: 'center' }}>
              <div className="card-icon" style={{ width: 46, height: 46, display: 'grid', placeItems: 'center', color: installed ? 'var(--success)' : 'var(--warn)' }}>
                {installed ? <Waves size={22} /> : <Cable size={22} />}
              </div>
              <div className="main-col" style={{ flex: 1 }}>
                <strong>{installed ? 'Câble virtuel détecté' : 'Câble virtuel non installé'}</strong>
                <span className="muted small">
                  {installed
                    ? `${status.cable_input ? 'CABLE Input' : 'Sortie virtuelle'}${status.cable_output ? ' + CABLE Output' : ''} prêt(s) à l’emploi`
                    : windows
                      ? 'VB-CABLE (VB-Audio) est gratuit et s’installe en un clic (autorisation administrateur requise).'
                      : 'L’installation automatique est réservée à Windows.'}
                </span>
              </div>
              <div className="row" style={{ gap: 6 }}>
                {status.cable_input && <Badge tone="success">CABLE Input</Badge>}
                {status.cable_output && <Badge tone="success">CABLE Output</Badge>}
              </div>
            </div>
            {windows && (
              <div className="va-tip" style={{ flex: '0 1 320px', display: 'flex', flexDirection: 'column', gap: 8, justifyContent: 'center' }}>
                <Button
                  variant="primary"
                  icon={<Download size={16} />}
                  loading={active}
                  disabled={active}
                  onClick={install}
                >
                  {installed ? 'Réinstaller / réparer VB-CABLE' : 'Installer VB-CABLE automatiquement'}
                </Button>
                <span className="muted small" style={{ textAlign: 'center' }}>
                  Pilote officiel VB-Audio · {formatBytes(status.download_size || 1318877)} · page <a href={status.official_page} target="_blank" rel="noreferrer">vb-audio.com <ExternalLink size={11} /></a>
                </span>
              </div>
            )}
          </div>

          {job && (
            <div className="job-item" style={{ borderColor: active ? 'rgba(56,189,248,0.35)' : undefined }}>
              <div className="job-item-head">
                <span className="job-item-title">{job.title}</span>
                <div className="row" style={{ gap: 6 }}>
                  <Badge tone={job.status === 'completed' ? 'success' : job.status === 'failed' ? 'danger' : job.status === 'cancelled' ? 'warn' : 'info'} dot={active}>
                    {job.status === 'completed' ? 'Terminé' : job.status === 'failed' ? 'Échec' : job.status === 'cancelled' ? 'Annulé' : job.status === 'running' ? 'En cours' : 'En file'}
                  </Badge>
                  {active && <Button variant="danger" size="sm" icon={<CircleStop size={14} />} onClick={cancel}>Annuler</Button>}
                </div>
              </div>
              <ProgressBar value={job.progress} label={<><span>{job.message}</span><span>{Math.round(job.progress * 100)} %</span></>} tone={job.status === 'failed' ? 'danger' : 'accent'} />
              {job.status === 'failed' && <Notice tone="danger">{job.error}</Notice>}
              {job.status === 'completed' && job.result?.reboot_recommended && (
                <Notice tone="warn">Le pilote est installé. Redémarrez Windows pour voir apparaître « CABLE Input » et « CABLE Output », puis cliquez sur Actualiser.</Notice>
              )}
              {job.logs && job.logs.length > 0 && <LogView lines={job.logs} maxHeight={170} />}
            </div>
          )}

          {!windows && (
            <Notice tone="info">
              Sur macOS ou Linux, utilisez un câble virtuel système (BlackHole, Loopback, PipeWire) puis sélectionnez-le dans RVC Studio → Temps réel. Le reste de la page décrit les périphériques détectés.
            </Notice>
          )}
          {windows && installed && job?.status === 'completed' && !job.result?.reboot_recommended && (
            <Notice tone="success">VB-CABLE est opérationnel. Ouvrez <Link to="/realtime">Temps réel</Link> et choisissez « CABLE Input » comme sortie virtuelle (dans RVC Studio ou dans votre logiciel).</Notice>
          )}
        </div>
      </Card>

      <div className="grid-2">
        <Card title="Comment router la voix" icon={<Radio size={17} />} subtitle="Schéma recommandé pour le streaming, le jeu ou les appels vocaux">
          <div className="song-flow">
            {[
              { n: 1, title: 'Micro physique → RVC Studio', text: 'Sélectionnez votre vrai micro dans l’onglet Temps réel. Votre voix est convertie en continu.' },
              { n: 2, title: 'RVC Studio → CABLE Input', text: 'La sortie audio de RVC Studio (ou de votre logiciel hôte) envoie la voix transformée dans « CABLE Input ».' },
              { n: 3, title: 'CABLE Output → Discord / OBS / Jeu', text: 'Dans le logiciel cible, choisissez « CABLE Output » comme micro. Il reçoit la voix RVC sans aucun câble physique.' },
              { n: 4, title: 'Écoute au casque', text: 'Utilisez un casque pour vous écouter sans larsen. Désactivez le retour micro de votre sortie réelle pour éviter tout écho.' },
            ].map((s) => (
              <div className="flow-step" key={s.n}>
                <span className="flow-num">{s.n}</span>
                <div className="main-col" style={{ flex: 1 }}>
                  <strong>{s.title}</strong>
                  <span className="muted small">{s.text}</span>
                </div>
              </div>
            ))}
          </div>
          <div className="row-wrap" style={{ marginTop: 12 }}>
            <Link to="/realtime" className="btn btn-primary btn-sm"><Radio size={14} /> Ouvrir le Temps réel</Link>
            <a className="btn btn-soft btn-sm" href="https://vb-audio.com/Cable/" target="_blank" rel="noreferrer"><Info size={14} /> Documentation VB-Audio <ExternalLink size={12} /></a>
          </div>
        </Card>

        <Card title="Périphériques audio détectés" icon={<MonitorSpeaker size={17} />} subtitle={`${deviceCount} périphérique(s) · détection via Windows (CIM / PnP)`}>
          {deviceCount === 0 ? (
            <EmptyState icon={<Volume2 size={22} />} title="Aucun périphérique listé" description="La détection audio n’a retourné aucun périphérique. Vérifiez votre carte son ou relancez l’analyse." action={<Button variant="secondary" onClick={() => load(true)}>Relancer l’analyse</Button>} />
          ) : (
            <div className="stack-sm">
              {status.devices.map((d: any, i: number) => (
                <div className="dataset-row" key={`${d.name}-${i}`} style={{ padding: '8px 10px' }}>
                  <Volume2 size={15} style={{ color: d.is_virtual ? 'var(--accent)' : 'var(--muted)' }} />
                  <div className="main-col">
                    <strong>{d.name}</strong>
                    <span>{d.kind}{d.manufacturer ? ` · ${d.manufacturer}` : ''}{d.status ? ` · ${d.status}` : ''}</span>
                  </div>
                  {d.is_virtual ? <Badge tone="success">Virtuel</Badge> : <Badge tone="neutral">Physique</Badge>}
                </div>
              ))}
            </div>
          )}
          {status.installer_ready && !installed && (
            <div className="muted small" style={{ marginTop: 10 }}>
              Installateur déjà téléchargé : <span className="mono">{status.installer_path}</span>
            </div>
          )}
        </Card>
      </div>

      <Card title="Installation manuelle (secours)" icon={<Info size={17} />}>
        <div className="va-tips">
          {(status.instructions || []).map((line: string, i: number) => (
            <div className="va-tip" key={i}>
              <div className="row" style={{ gap: 8, alignItems: 'flex-start' }}>
                <span className="flow-num" style={{ flex: '0 0 auto' }}>{i + 1}</span>
                <span className="small" style={{ color: 'var(--text-soft)' }}>{line}</span>
              </div>
            </div>
          ))}
        </div>
        <Notice tone="info" style={{ marginTop: 12 }}>
          Si l’installation échoue ou si la fenêtre d’autorisation administrateur (UAC) est refusée, téléchargez le pilote officiel depuis <a href={status.official_page} target="_blank" rel="noreferrer">vb-audio.com/Cable</a>, exécutez <span className="mono">VBCABLE_Setup_x64.exe</span> en administrateur, puis redémarrez Windows. Le pilote reste entièrement gratuit ; il n’est pas redistribué avec RVC Studio.
        </Notice>
      </Card>
    </div>
  );
}
