import React, { useEffect, useRef, useState } from 'react';
import {
  AudioLines,
  CircleStop,
  Download,
  FileAudio,
  Info,
  Music2,
  RefreshCw,
  Scissors,
  Sparkles,
  Trash2,
  Waves,
} from 'lucide-react';
import { AUDIO_ACCEPT, apiGet, apiPostForm, cancelJob, errorMessage, isJobActive, Job, watchJob } from '../api';
import {
  AudioPlayer,
  Badge,
  Button,
  Card,
  FileDrop,
  LogView,
  Notice,
  ProgressBar,
  Spinner,
  cls,
  formatBytes,
  formatDuration,
  useToast,
} from '../components/ui';

export default function Separate() {
  const toast = useToast();
  const [models, setModels] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [modelFile, setModelFile] = useState('UVR-MDX-NET-Inst_HQ_3.onnx');
  const [format, setFormat] = useState('wav');
  const [file, setFile] = useState<File | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [showLogs, setShowLogs] = useState(false);
  const abortRef = useRef<{ aborted: boolean } | null>(null);

  const loadModels = async () => {
    try {
      const res = await apiGet('/api/separator/models');
      const list = res.models || [];
      setModels(list);
      if (list.length && !list.some((m: any) => m.filename === modelFile)) setModelFile(list[0].filename);
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadModels();
    return () => {
      if (abortRef.current) abortRef.current.aborted = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const active = isJobActive(job);
  const result = job?.status === 'completed' ? job.result : null;
  const selected = models.find((m) => m.filename === modelFile);

  const run = async () => {
    if (!file) {
      toast.info('Ajoutez un fichier audio à séparer');
      return;
    }
    try {
      setShowLogs(false);
      const form = new FormData();
      form.append('file', file);
      form.append('model_filename', modelFile);
      form.append('output_format', format);
      const res = await apiPostForm('/api/separate', form);
      setJob(res.job);
      const controller = { aborted: false };
      abortRef.current = controller;
      const final = await watchJob(res.job.id, (j) => setJob(j), { interval: 1000, logs: 300, signal: controller });
      setJob(final);
      if (final.status === 'completed') toast.success('Séparation terminée');
      else if (final.status === 'failed') toast.error(final.error || 'La séparation a échoué');
      loadModels();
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
        <Card><Spinner label="Chargement des modèles de séparation…" /></Card>
      </div>
    );
  }

  return (
    <div className="page-stack">
      <div className="split-layout">
        <Card title="Séparer voix & instrumental" icon={<Scissors size={17} />} subtitle="Extrayez la voix (Vocals) et l’accompagnement (Instrumental) avec les modèles UVR MDX-Net ONNX">
          <div className="stack">
            <FileDrop
              accept={AUDIO_ACCEPT}
              files={file ? [file] : []}
              disabled={active}
              onFiles={(fs) => {
                setFile(fs[0]);
                if (!active) setJob(null);
              }}
              label={file ? 'Remplacer le fichier' : 'Déposez un morceau ou un enregistrement'}
              hint="WAV, MP3, FLAC, OGG, M4A… · fonctionne mieux sur des mixes stéréo"
            />
            {file && (
              <div className="row-wrap">
                <Badge tone="info">{formatBytes(file.size)}</Badge>
                <Button variant="ghost" size="sm" icon={<Trash2 size={14} />} disabled={active} onClick={() => { setFile(null); setJob(null); }}>
                  Retirer
                </Button>
              </div>
            )}
            <div className="form-grid">
              <div className="field">
                <span className="field-label">Format des pistes</span>
                <select className="select" value={format} disabled={active} onChange={(e) => setFormat(e.target.value)}>
                  <option value="wav">WAV (sans perte)</option>
                  <option value="flac">FLAC (sans perte compressé)</option>
                  <option value="mp3">MP3</option>
                </select>
              </div>
              <div className="field">
                <span className="field-label">Moteur</span>
                <div className="input" style={{ display: 'flex', alignItems: 'center', gap: 8, background: 'rgba(7,11,16,0.4)' }}>
                  <Badge tone="info">UVR MDX-Net</Badge>
                  <span className="muted small">ONNX Runtime · CPU/GPU</span>
                </div>
              </div>
            </div>
            <Button variant="primary" size="lg" icon={<Sparkles size={17} />} loading={active} disabled={!file || active} onClick={run} className="is-block">
              {active ? 'Séparation en cours…' : 'Séparer la voix et l’instrumental'}
            </Button>
            <Notice tone="info">
              La première utilisation d’un modèle le télécharge automatiquement depuis le dépôt officiel UVR (environ 67 Mo) dans <span className="mono">assets/uvr</span>. Le traitement sur CPU prend plusieurs secondes par minute d’audio.
            </Notice>
          </div>
        </Card>

        <div className="stack">
          <Card title="Modèles de séparation" icon={<Waves size={17} />} subtitle="Choisissez le modèle adapté à votre besoin">
            <div className="stack-sm">
              {models.map((m) => (
                <button
                  key={m.filename}
                  type="button"
                  className={cls('catalog-group', m.filename === modelFile && 'is-selected')}
                  style={{ cursor: 'pointer', textAlign: 'left', borderColor: m.filename === modelFile ? 'rgba(45,212,191,0.55)' : undefined, background: m.filename === modelFile ? 'rgba(45,212,191,0.07)' : undefined }}
                  onClick={() => !active && setModelFile(m.filename)}
                >
                  <span className="card-icon" style={{ width: 34, height: 34, flex: '0 0 auto' }}>
                    <AudioLines size={15} />
                  </span>
                  <div className="main-col">
                    <strong>{m.label}</strong>
                    <span>{m.description}</span>
                    <div className="row-wrap" style={{ marginTop: 4 }}>
                      <Badge tone={m.installed ? 'success' : 'neutral'} dot={m.installed}>{m.installed ? `Installé · ${formatBytes(m.size_bytes)}` : 'Téléchargement auto'}</Badge>
                      {m.default && <Badge tone="info">Recommandé</Badge>}
                    </div>
                  </div>
                  <span className="radio-dot" style={{ width: 16, height: 16, borderRadius: '50%', border: `2px solid ${m.filename === modelFile ? 'var(--accent)' : 'var(--border-strong)'}`, display: 'grid', placeItems: 'center', flex: '0 0 auto' }}>
                    {m.filename === modelFile && <span style={{ width: 8, height: 8, borderRadius: '50%', background: 'var(--accent)' }} />}
                  </span>
                </button>
              ))}
            </div>
            <div className="row-wrap" style={{ marginTop: 10 }}>
              <Button variant="ghost" size="sm" icon={<RefreshCw size={14} />} onClick={loadModels}>Actualiser</Button>
              {selected && <span className="muted small mono">{selected.filename}</span>}
            </div>
          </Card>

          {job && (
            <Card
              title="Progression & pistes"
              icon={<Music2 size={17} />}
              actions={active ? <Button variant="danger" size="sm" icon={<CircleStop size={14} />} onClick={cancel}>Annuler</Button> : undefined}
            >
              <div className="stack">
                <div className="row-wrap">
                  <Badge tone={job.status === 'completed' ? 'success' : job.status === 'failed' ? 'danger' : job.status === 'cancelled' ? 'warn' : 'info'} dot={active}>
                    {job.status === 'completed' ? 'Terminé' : job.status === 'failed' ? 'Échec' : job.status === 'cancelled' ? 'Annulé' : job.status === 'running' ? 'En cours' : 'En file'}
                  </Badge>
                  <span className="muted small">{job.message}</span>
                </div>
                {(active || job.status === 'failed') && (
                  <ProgressBar value={job.progress} label={<><span>{job.message}</span><span>{Math.round(job.progress * 100)} %</span></>} tone={job.status === 'failed' ? 'danger' : 'accent'} />
                )}
                {job.status === 'failed' && <Notice tone="danger">{job.error}</Notice>}
                {result && (
                  <>
                    <div className="row-wrap">
                      <Badge tone={result.engine === 'uvr' ? 'success' : 'warn'}>{result.engine === 'uvr' ? 'UVR MDX-Net' : 'DSP de secours'}</Badge>
                      <Badge tone="neutral">{result.elapsed} s</Badge>
                      <Badge tone="info">{(result.stems || []).length} piste(s)</Badge>
                    </div>
                    {result.engine !== 'uvr' && (
                      <Notice tone="warn">Le modèle UVR n’a pas pu être chargé : un mode DSP de secours (moins précis) a été utilisé. Vérifiez les ressources ou réessayez.</Notice>
                    )}
                    <div className="stack">
                      {(result.stems || []).map((s: any) => (
                        <AudioPlayer
                          key={s.filename}
                          src={s.url}
                          filename={`${s.stem} — ${s.filename}`}
                          subtitle={`${formatDuration(s.duration)} · ${s.sr || '—'} Hz · ${formatBytes(s.size_bytes)}`}
                        />
                      ))}
                    </div>
                  </>
                )}
                {job.logs && job.logs.length > 0 && (
                  <div>
                    <Button variant="ghost" size="sm" onClick={() => setShowLogs((v) => !v)}>
                      {showLogs ? 'Masquer le journal' : 'Afficher le journal'}
                    </Button>
                    {showLogs && <div style={{ marginTop: 8 }}><LogView lines={job.logs} maxHeight={200} /></div>}
                  </div>
                )}
              </div>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
