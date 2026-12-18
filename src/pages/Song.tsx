import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Link, useLocation } from 'react-router-dom';
import {
  ArrowRight,
  AudioLines,
  Check,
  CircleStop,
  Combine,
  Disc3,
  FileAudio,
  Mic2,
  Music2,
  RefreshCw,
  Rocket,
  Scissors,
  SlidersHorizontal,
  Sparkles,
  Wand2,
} from 'lucide-react';
import { AUDIO_ACCEPT, apiGet, apiPostForm, cancelJob, errorMessage, isJobActive, Job, watchJob } from '../api';
import {
  AudioPlayer,
  Badge,
  Button,
  Card,
  Collapse,
  EmptyState,
  Field,
  FileDrop,
  IconButton,
  LogView,
  Notice,
  ProgressBar,
  Slider,
  cls,
  formatBytes,
  formatDuration,
  useToast,
} from '../components/ui';

const MODEL_COLORS: Record<string, [string, string]> = {
  teal: ['rgba(45,212,191,0.4)', 'rgba(56,189,248,0.15)'],
  violet: ['rgba(167,139,250,0.42)', 'rgba(244,114,182,0.16)'],
  pink: ['rgba(244,114,182,0.42)', 'rgba(251,191,36,0.15)'],
  amber: ['rgba(251,191,36,0.42)', 'rgba(251,113,133,0.15)'],
  sky: ['rgba(56,189,248,0.42)', 'rgba(45,212,191,0.15)'],
};

export default function Song() {
  const toast = useToast();
  const location = useLocation();
  const [models, setModels] = useState<any[]>([]);
  const [indices, setIndices] = useState<any[]>([]);
  const [sepModels, setSepModels] = useState<any[]>([]);
  const [methods, setMethods] = useState<Record<string, boolean>>({});
  const [loading, setLoading] = useState(true);

  const [file, setFile] = useState<File | null>(null);
  const [modelId, setModelId] = useState('');
  const [indexFile, setIndexFile] = useState('');
  const [speakerId, setSpeakerId] = useState(0);
  const [pitch, setPitch] = useState(0);
  const [f0Method, setF0Method] = useState('harvest');
  const [indexRate, setIndexRate] = useState(0.75);
  const [rmsMix, setRmsMix] = useState(0.25);
  const [protect, setProtect] = useState(0.33);
  const [formant, setFormant] = useState(0);
  const [sepModel, setSepModel] = useState('UVR-MDX-NET-Inst_HQ_3.onnx');
  const [instGain, setInstGain] = useState(0);
  const [vocGain, setVocGain] = useState(0);
  const [format, setFormat] = useState('wav');

  const [job, setJob] = useState<Job | null>(null);
  const [showLogs, setShowLogs] = useState(false);
  const abortRef = useRef<{ aborted: boolean } | null>(null);

  useEffect(() => {
    Promise.all([
      apiGet('/api/models'),
      apiGet('/api/indices'),
      apiGet('/api/separator/models'),
      apiGet('/api/f0/methods'),
      apiGet('/api/settings').catch(() => ({})),
    ])
      .then(([m, ix, sep, f0, s]) => {
        const usable = (m.models || []).filter((x: any) => x.valid !== false);
        setModels(usable);
        setIndices(ix.indices || []);
        setSepModels(sep.models || []);
        setMethods(f0.methods || {});
        setF0Method(f0.default || 'harvest');
        setFormat(s.settings?.output_format && s.settings.output_format !== 'mp3' ? s.settings.output_format : 'mp3');
        if (usable.length) {
          const wanted = new URLSearchParams(location.search).get('model');
          const first = usable.find((x: any) => x.id === wanted) || usable.find((x: any) => x.kind === 'pth') || usable[0];
          setModelId(first.id);
        }
      })
      .catch((err) => toast.error(errorMessage(err)))
      .finally(() => setLoading(false));
    return () => {
      if (abortRef.current) abortRef.current.aborted = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const selectedModel = useMemo(() => models.find((m) => m.id === modelId), [models, modelId]);
  const pthModels = models.filter((m) => m.kind === 'pth');

  useEffect(() => {
    if (!selectedModel) return;
    const auto = selectedModel.index_path ? String(selectedModel.index_path).split(/[\\/]/).pop() : '';
    setIndexFile(auto || '');
  }, [modelId]); // eslint-disable-line react-hooks/exhaustive-deps

  const active = isJobActive(job);
  const result = job?.status === 'completed' ? job.result : null;
  const progress = job?.progress ?? 0;

  const steps = [
    { label: 'Séparation UVR', sub: 'Voix et instrumental isolés par MDX-Net', icon: <Scissors size={15} />, done: job?.status === 'completed' || progress >= 0.52, active: active && progress < 0.52 },
    { label: 'Conversion RVC', sub: `Voix transformée avec ${selectedModel?.display_name || 'le modèle'}`, icon: <Mic2 size={15} />, done: job?.status === 'completed' || progress >= 0.88, active: active && progress >= 0.52 && progress < 0.88 },
    { label: 'Mixage & encodage', sub: 'Voix + instrumental réunis dans un fichier prêt à écouter', icon: <Combine size={15} />, done: job?.status === 'completed', active: active && progress >= 0.88 },
  ];

  const run = async () => {
    if (!file) return toast.info('Ajoutez un MP3 ou un fichier audio');
    if (!modelId) return toast.info('Choisissez un modèle de voix');
    try {
      setShowLogs(false);
      const form = new FormData();
      form.append('file', file);
      form.append('model_id', modelId);
      form.append('index_file', indexFile || '');
      const spk = pthModels.find((m) => m.id === modelId)?.n_spk || 1;
      form.append('speaker_id', String(Math.min(speakerId, Math.max(0, spk - 1))));
      form.append('pitch', String(pitch));
      form.append('f0_method', f0Method);
      form.append('index_rate', String(indexRate));
      form.append('rms_mix_rate', String(rmsMix));
      form.append('protect', String(protect));
      form.append('formant', String(formant));
      form.append('output_format', format);
      form.append('separation_model', sepModel);
      form.append('instrumental_gain_db', String(instGain));
      form.append('vocal_gain_db', String(vocGain));
      const res = await apiPostForm('/api/song/convert', form);
      setJob(res.job);
      const controller = { aborted: false };
      abortRef.current = controller;
      const final = await watchJob(res.job.id, (j) => setJob(j), { interval: 900, logs: 400, signal: controller });
      if (controller.aborted) return;
      setJob(final);
      if (final.status === 'completed') toast.success('Chanson convertie avec succès');
      else if (final.status === 'failed') toast.error(final.error || 'La conversion a échoué');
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
        <Card><div className="muted">Chargement…</div></Card>
      </div>
    );
  }

  const spkCount = selectedModel?.kind === 'pth' ? Math.max(1, selectedModel.n_spk || 1) : 1;

  return (
    <div className="page-stack">
      <div className="song-hero">
        <Card
          title="MP3 → RVC : changez la voix d’une chanson"
          icon={<Disc3 size={17} />}
          subtitle="Déposez un morceau : la voix est séparée de l’instrumental, transformée par votre modèle RVC, puis remixée automatiquement."
        >
          <div className="stack">
            {pthModels.length === 0 && models.length === 0 ? (
              <Notice tone="warn">
                Aucun modèle de voix installé. <Link to="/models">Importez un modèle .pth ou .onnx</Link> (ou téléchargez-en un depuis le catalogue Hugging Face) pour commencer.
              </Notice>
            ) : null}
            <FileDrop
              accept={AUDIO_ACCEPT}
              files={file ? [file] : []}
              disabled={active}
              onFiles={(fs) => {
                setFile(fs[0]);
                if (!active && job && !isJobActive(job)) setJob(null);
              }}
              label={file ? 'Remplacer le morceau' : 'Déposez votre MP3, WAV, FLAC, M4A…'}
              hint="Tous les formats audio sont acceptés · le résultat est enregistré dans Fichiers"
            />
            {file && (
              <div className="row-wrap">
                <Badge tone="info">{formatBytes(file.size)}</Badge>
                <Badge tone="neutral">{file.name}</Badge>
                <Button variant="ghost" size="sm" disabled={active} onClick={() => { setFile(null); if (!active) setJob(null); }}>Retirer</Button>
              </div>
            )}

            <div className="form-grid">
              <Field label="Voix cible (modèle RVC)">
                <select className="select" value={modelId} onChange={(e) => setModelId(e.target.value)} disabled={active}>
                  {models.map((m) => (
                    <option key={m.id} value={m.id}>{(m.icon ? m.icon + ' ' : '')}{m.display_name} · {m.kind?.toUpperCase()} {m.sr ? `${m.sr / 1000}k` : ''}</option>
                  ))}
                </select>
              </Field>
              <Field label="Index de similarité (FAISS)">
                <select className="select" value={indexFile} onChange={(e) => setIndexFile(e.target.value)} disabled={active || indexRate <= 0}>
                  <option value="">Aucun index</option>
                  {indices.map((ix) => (
                    <option key={ix.filename} value={ix.filename}>{ix.filename}{ix.used_by?.length ? ' · lié' : ''}</option>
                  ))}
                </select>
              </Field>
              <Field label="Méthode F0 (hauteur)">
                <select className="select" value={f0Method} onChange={(e) => setF0Method(e.target.value)} disabled={active}>
                  {Object.entries(methods).filter(([, ok]) => ok).map(([k]) => (
                    <option key={k} value={k}>{k === 'harvest' ? 'Harvest — qualité studio (recommandé)' : k === 'rmvpe' ? 'RMVPE — rapide' : k.toUpperCase()}</option>
                  ))}
                </select>
              </Field>
              <Field label="Format du résultat final">
                <select className="select" value={format} onChange={(e) => setFormat(e.target.value)} disabled={active}>
                  {['mp3', 'wav', 'flac', 'ogg', 'm4a', 'opus'].map((f) => <option key={f} value={f}>{f.toUpperCase()}{f === 'wav' ? ' (sans perte)' : f === 'mp3' ? ' (320 kbps)' : ''}</option>)}
                </select>
              </Field>
              {spkCount > 1 && (
                <Field label="Locuteur du modèle">
                  <select className="select" value={speakerId} onChange={(e) => setSpeakerId(parseInt(e.target.value))} disabled={active}>
                    {(selectedModel?.speakers || []).slice(0, spkCount).map((sp: any, i: number) => (
                      <option key={i} value={sp.id ?? i}>{sp.name || `Locuteur ${i}`}</option>
                    ))}
                  </select>
                </Field>
              )}
              <Field label="Modèle de séparation UVR">
                <select className="select" value={sepModel} onChange={(e) => setSepModel(e.target.value)} disabled={active}>
                  {sepModels.map((m) => (
                    <option key={m.filename} value={m.filename}>{m.label}{m.installed ? '' : ' (téléchargement auto)'}</option>
                  ))}
                </select>
              </Field>
            </div>

            <div className="stack-sm">
              <div className="row-between">
                <span className="field-label">Transposition de la voix</span>
                <span className="badge badge-info">{pitch > 0 ? '+' : ''}{pitch} demi-tons</span>
              </div>
              <Slider label="Pitch" value={pitch} min={-24} max={24} step={1} onChange={setPitch} format={(v) => `${v > 0 ? '+' : ''}${v} st`} hint="Voix d'homme vers femme : +12 · femme vers homme : −12 · même registre : 0" />
            </div>

            <Collapse title="Réglages avancés (similarité, expressions, mixage)">
              <div className="stack">
                <Slider label="Force de l’index" value={indexRate} min={0} max={1} step={0.01} onChange={setIndexRate} format={(v) => v.toFixed(2)} hint="Équilibre entre timbre du modèle et similarité avec la voix d’origine" />
                <Slider label="Respiration / enveloppe RMS" value={rmsMix} min={0} max={1} step={0.01} onChange={setRmsMix} format={(v) => v.toFixed(2)} hint="1 = volume du modèle, 0 = volume de la voix d’origine" />
                <Slider label="Protection des consonnes" value={protect} min={0} max={0.5} step={0.01} onChange={setProtect} format={(v) => v.toFixed(2)} />
                <Slider label="Formant" value={formant} min={-6} max={6} step={0.5} onChange={setFormant} format={(v) => `${v > 0 ? '+' : ''}${v.toFixed(1)}`} />
                <div className="form-grid">
                  <div className="field">
                    <div className="row-between"><span className="field-label">Volume voix</span><span className="small muted">{vocGain > 0 ? '+' : ''}{vocGain} dB</span></div>
                    <input type="range" min={-12} max={12} step={0.5} value={vocGain} onChange={(e) => setVocGain(parseFloat(e.target.value))} />
                  </div>
                  <div className="field">
                    <div className="row-between"><span className="field-label">Volume instrumental</span><span className="small muted">{instGain > 0 ? '+' : ''}{instGain} dB</span></div>
                    <input type="range" min={-12} max={12} step={0.5} value={instGain} onChange={(e) => setInstGain(parseFloat(e.target.value))} />
                  </div>
                </div>
              </div>
            </Collapse>

            <Button variant="primary" size="lg" icon={<Rocket size={18} />} loading={active} disabled={!file || !modelId || active} onClick={run} className="is-block">
              {active ? 'Conversion en cours…' : 'Séparer, convertir et remixer'}
            </Button>
            <div className="muted small" style={{ textAlign: 'center' }}>
              La première séparation télécharge le modèle UVR si besoin. Comptez 1 à 3 min sur CPU pour une chanson de 3 minutes.
            </div>
          </div>
        </Card>

        <div className="stack">
          <Card
            title="Progression"
            icon={<Wand2 size={17} />}
            actions={active ? <Button variant="danger" size="sm" icon={<CircleStop size={14} />} onClick={cancel}>Annuler</Button> : undefined}
          >
            <div className="stack">
              <div className="song-flow">
                {steps.map((s, i) => (
                  <div key={s.label} className={cls('flow-step', s.done && 'is-done', s.active && 'is-active')}>
                    <span className="flow-num">{s.done ? <Check size={13} /> : i + 1}</span>
                    <div className="main-col" style={{ flex: 1 }}>
                      <strong>{s.label}</strong>
                      <span className="muted small">{s.sub}</span>
                    </div>
                    <span style={{ color: s.done ? 'var(--success)' : s.active ? 'var(--accent-2)' : 'var(--muted-2)' }}>{s.icon}</span>
                  </div>
                ))}
              </div>
              {job && (
                <>
                  <ProgressBar value={job.progress} label={<><span>{job.message}</span><span>{Math.round(job.progress * 100)} %</span></>} tone={job.status === 'failed' ? 'danger' : job.status === 'completed' ? 'success' : 'accent'} />
                  <div className="row-wrap">
                    <Badge tone={job.status === 'completed' ? 'success' : job.status === 'failed' ? 'danger' : job.status === 'cancelled' ? 'warn' : 'info'} dot={active}>
                      {job.status === 'completed' ? 'Terminé' : job.status === 'failed' ? 'Échec' : job.status === 'cancelled' ? 'Annulé' : job.status === 'running' ? 'En cours' : 'En file'}
                    </Badge>
                    {result?.elapsed != null && <Badge tone="neutral">{result.elapsed} s</Badge>}
                    {result?.separation?.engine && <Badge tone={result.separation.engine === 'uvr' ? 'info' : 'warn'}>{result.separation.engine === 'uvr' ? 'UVR MDX-Net' : 'DSP de secours'}</Badge>}
                  </div>
                  {job.status === 'failed' && <Notice tone="danger">{job.error}</Notice>}
                  <div>
                    <Button variant="ghost" size="sm" onClick={() => setShowLogs((v) => !v)}>{showLogs ? 'Masquer le journal détaillé' : 'Afficher le journal détaillé'}</Button>
                    {showLogs && <div style={{ marginTop: 8 }}><LogView lines={job.logs || []} maxHeight={220} /></div>}
                  </div>
                </>
              )}
              {!job && (
                <EmptyState
                  icon={<Music2 size={24} />}
                  title="Prêt à transformer une chanson"
                  description="Le pipeline enchaîne automatiquement séparation vocale UVR, conversion RVC de la voix et remixage avec l’instrumental."
                />
              )}
            </div>
          </Card>

          {result && (
            <Card title="Résultat" icon={<Sparkles size={17} />} subtitle={`${result.filename} · ${formatDuration(result.duration)} · ${result.sr} Hz · ${result.channels} canal(aux)`}>
              <div className="stack">
                <AudioPlayer src={result.url} filename={result.filename} subtitle={`${formatDuration(result.duration)} · ${formatBytes(result.size_bytes)} · ${String(result.format).toUpperCase()}`} />
                <div className="row-wrap">
                  <Link to="/outputs" className="btn btn-soft btn-sm">Ouvrir dans Fichiers <ArrowRight size={14} /></Link>
                  {result.separation?.vocals_url && result.separation?.instrumental_url && (
                    <span className="muted small">Pistes séparées conservées dans outputs/songs/</span>
                  )}
                </div>
                {result.separation?.vocals_url && (
                  <Collapse title="Pistes séparées (voix isolée & instrumental)">
                    <div className="stack-sm">
                      {result.separation.vocals_url && <AudioPlayer compact src={result.separation.vocals_url} filename="Voix isolée" subtitle="Avant conversion RVC" />}
                      {result.separation.instrumental_url && <AudioPlayer compact src={result.separation.instrumental_url} filename="Instrumental" subtitle="Piste d’accompagnement UVR" />}
                    </div>
                  </Collapse>
                )}
              </div>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
