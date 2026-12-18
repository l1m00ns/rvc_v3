import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  ArrowDown,
  ArrowUp,
  CircleStop,
  Combine,
  FileAudio,
  Files,
  Gauge,
  Layers,
  Music2,
  Play,
  RefreshCw,
  Scissors,
  SlidersHorizontal,
  Trash2,
  TrendingUp,
  Volume2,
  Wand2,
} from 'lucide-react';
import { AUDIO_ACCEPT, apiGet, apiPostForm, cancelJob, errorMessage, isJobActive, Job, watchJob } from '../api';
import {
  AudioPlayer,
  Badge,
  Button,
  Card,
  FileDrop,
  Field,
  LogView,
  Notice,
  ProgressBar,
  Slider,
  Tabs,
  formatBytes,
  formatDuration,
  useToast,
} from '../components/ui';

function useToolJob() {
  const toast = useToast();
  const [job, setJob] = useState<Job | null>(null);
  const abortRef = useRef<{ aborted: boolean } | null>(null);
  useEffect(() => {
    return () => {
      if (abortRef.current) abortRef.current.aborted = true;
    };
  }, []);
  const active = isJobActive(job);
  const result = job?.status === 'completed' ? job.result : null;
  const run = useCallback(
    async (path: string, form: FormData, okMessage: string) => {
      try {
        const res = await apiPostForm(path, form);
        setJob(res.job);
        const controller = { aborted: false };
        abortRef.current = controller;
        const final = await watchJob(res.job.id, (j) => setJob(j), { interval: 800, logs: 300, signal: controller });
        if (controller.aborted) return;
        setJob(final);
        if (final.status === 'completed') toast.success(okMessage);
        else if (final.status === 'failed') toast.error(final.error || 'Le traitement a échoué');
      } catch (err) {
        toast.error(errorMessage(err));
      }
    },
    [toast],
  );
  const cancel = async () => {
    if (!job) return;
    try {
      await cancelJob(job.id);
      toast.info('Annulation demandée');
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };
  return { job, active, result, run, cancel, setJob };
}

function JobStatus({ job, active, onCancel, children }: { job: Job | null; active: boolean; onCancel: () => void; children?: React.ReactNode }) {
  const [logs, setLogs] = useState(false);
  if (!job) return null;
  const failed = job.status === 'failed';
  return (
    <Card
      title="Résultat du traitement"
      icon={<Wand2 size={17} />}
      actions={active ? <Button variant="danger" size="sm" icon={<CircleStop size={14} />} onClick={onCancel}>Annuler</Button> : undefined}
    >
      <div className="stack">
        <div className="row-wrap">
          <Badge tone={job.status === 'completed' ? 'success' : failed ? 'danger' : job.status === 'cancelled' ? 'warn' : 'info'} dot={active}>
            {job.status === 'completed' ? 'Terminé' : failed ? 'Échec' : job.status === 'cancelled' ? 'Annulé' : job.status === 'running' ? 'En cours' : 'En file'}
          </Badge>
          <span className="muted small">{job.message}</span>
        </div>
        {(active || failed) && <ProgressBar value={job.progress} label={<><span>{job.message}</span><span>{Math.round(job.progress * 100)} %</span></>} tone={failed ? 'danger' : 'accent'} />}
        {failed && <Notice tone="danger">{job.error}</Notice>}
        {children}
        {job.logs && job.logs.length > 0 && (
          <div>
            <Button variant="ghost" size="sm" onClick={() => setLogs((v) => !v)}>{logs ? 'Masquer le journal' : 'Afficher le journal'}</Button>
            {logs && <div style={{ marginTop: 8 }}><LogView lines={job.logs} maxHeight={180} /></div>}
          </div>
        )}
      </div>
    </Card>
  );
}

/* ------------------------------------------------------------------ split */
function SplitTool() {
  const toast = useToast();
  const { job, active, result, run, cancel, setJob } = useToolJob();
  const [file, setFile] = useState<File | null>(null);
  const [mode, setMode] = useState<'silence' | 'fixed' | 'parts'>('silence');
  const [threshold, setThreshold] = useState(-40);
  const [minLength, setMinLength] = useState(1500);
  const [minInterval, setMinInterval] = useState(400);
  const [maxSil, setMaxSil] = useState(500);
  const [segmentSeconds, setSegmentSeconds] = useState(10);
  const [parts, setParts] = useState(2);

  const submit = () => {
    if (!file) {
      toast.info('Ajoutez un fichier audio');
      return;
    }
    const form = new FormData();
    form.append('file', file);
    form.append('mode', mode);
    form.append('threshold_db', String(threshold));
    form.append('min_length_ms', String(minLength));
    form.append('min_interval_ms', String(minInterval));
    form.append('hop_size_ms', '15');
    form.append('max_sil_kept_ms', String(maxSil));
    form.append('segment_seconds', String(segmentSeconds));
    form.append('parts', String(parts));
    run('/api/tools/split', form, 'Découpe terminée');
  };

  return (
    <div className="convert-layout">
      <Card title="Découper un audio" icon={<Scissors size={17} />} subtitle="Par silences (idéal pour préparer un dataset), en segments fixes ou en N parties égales">
        <div className="stack">
          <FileDrop accept={AUDIO_ACCEPT} files={file ? [file] : []} disabled={active} onFiles={(fs) => { setFile(fs[0]); if (!active) setJob(null); }} label="Déposez l’audio à découper" />
          <Tabs
            tabs={[
              { id: 'silence', label: 'Silences' },
              { id: 'fixed', label: 'Segments fixes' },
              { id: 'parts', label: 'N parties' },
            ]}
            value={mode}
            onChange={(v) => setMode(v as any)}
          />
          {mode === 'silence' && (
            <>
              <Slider label="Seuil de silence" value={threshold} min={-60} max={-15} step={1} onChange={setThreshold} format={(v) => `${v} dB`} hint="Les passages sous ce niveau sont considérés comme du silence" />
              <div className="form-grid-3">
                <Field label="Durée min. d’un segment (ms)"><input className="input" type="number" min={100} step={100} value={minLength} onChange={(e) => setMinLength(parseInt(e.target.value || '1000'))} /></Field>
                <Field label="Silence min. à couper (ms)"><input className="input" type="number" min={50} step={50} value={minInterval} onChange={(e) => setMinInterval(parseInt(e.target.value || '300'))} /></Field>
                <Field label="Silence conservé (ms)"><input className="input" type="number" min={10} step={10} value={maxSil} onChange={(e) => setMaxSil(parseInt(e.target.value || '300'))} /></Field>
              </div>
            </>
          )}
          {mode === 'fixed' && (
            <div className="form-grid">
              <Field label="Durée de chaque segment (secondes)"><input className="input" type="number" min={0.2} step={0.5} value={segmentSeconds} onChange={(e) => setSegmentSeconds(Math.max(0.2, parseFloat(e.target.value || '1')))} /></Field>
            </div>
          )}
          {mode === 'parts' && (
            <div className="form-grid">
              <Field label="Nombre de parties égales"><input className="input" type="number" min={1} max={200} value={parts} onChange={(e) => setParts(Math.max(1, parseInt(e.target.value || '2')))} /></Field>
            </div>
          )}
          <Button variant="primary" size="lg" icon={<Scissors size={17} />} loading={active} disabled={!file || active} onClick={submit} className="is-block">
            {active ? 'Découpe en cours…' : 'Découper l’audio'}
          </Button>
        </div>
      </Card>
      <div className="stack">
        <JobStatus job={job} active={active} onCancel={cancel}>
          {result && (
            <>
              <div className="row-wrap">
                <Badge tone="success">{result.count} segment(s)</Badge>
                <Badge tone="neutral">Source : {formatDuration(result.source_duration)}</Badge>
              </div>
              <div className="result-list" style={{ maxHeight: 480, overflowY: 'auto' }}>
                {(result.items || []).map((it: any) => (
                  <AudioPlayer key={it.rel_path} compact src={it.url} filename={it.filename} subtitle={`${formatDuration(it.duration)} · ${formatBytes(it.size_bytes)}`} />
                ))}
              </div>
            </>
          )}
        </JobStatus>
        {!job && (
          <Card title="Astuce dataset" icon={<Layers size={17} />}>
            <p className="muted small">Pour entraîner une voix RVC, découpez vos longues prises en segments de 3 à 15 secondes, sans silence excessif. Le prétraitement de l’entraînement redécoupera ensuite en segments de ~2 à 4 s.</p>
          </Card>
        )}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ merge */
function MergeTool() {
  const toast = useToast();
  const { job, active, result, run, cancel, setJob } = useToolJob();
  const [files, setFiles] = useState<File[]>([]);
  const [gapMs, setGapMs] = useState(0);
  const [format, setFormat] = useState('wav');

  const move = (i: number, dir: number) => {
    const j = i + dir;
    if (j < 0 || j >= files.length) return;
    const next = [...files];
    [next[i], next[j]] = [next[j], next[i]];
    setFiles(next);
  };
  const submit = () => {
    if (files.length === 0) {
      toast.info('Ajoutez au moins un fichier');
      return;
    }
    const form = new FormData();
    for (const f of files) form.append('files', f);
    form.append('gap_ms', String(gapMs));
    form.append('output_format', format);
    run('/api/tools/merge', form, 'Fusion audio terminée');
  };
  return (
    <div className="convert-layout">
      <Card title="Fusionner des audios" icon={<Combine size={17} />} subtitle="Concaténez plusieurs pistes dans l’ordre choisi (rééchantillonnage automatique vers la fréquence du premier fichier)">
        <div className="stack">
          <FileDrop accept={AUDIO_ACCEPT} multiple files={files} disabled={active} onFiles={(fs) => setFiles((p) => [...p, ...fs])} label="Déposez les pistes à assembler" hint="L’ordre de la liste est l’ordre de lecture" />
          {files.length > 0 && (
            <div className="stack-sm">
              {files.map((f, i) => (
                <div className="dataset-row" key={`${f.name}-${i}`}>
                  <Badge tone="neutral">{i + 1}</Badge>
                  <div className="main-col"><strong>{f.name}</strong><span>{formatBytes(f.size)}</span></div>
                  <Button variant="ghost" size="sm" disabled={i === 0 || active} onClick={() => move(i, -1)}><ArrowUp size={13} /></Button>
                  <Button variant="ghost" size="sm" disabled={i === files.length - 1 || active} onClick={() => move(i, 1)}><ArrowDown size={13} /></Button>
                  <Button variant="ghost" size="sm" disabled={active} onClick={() => setFiles((p) => p.filter((_, idx) => idx !== i))}><Trash2 size={13} /></Button>
                </div>
              ))}
            </div>
          )}
          <div className="form-grid">
            <Field label="Silence entre les pistes (ms)"><input className="input" type="number" min={0} step={50} value={gapMs} onChange={(e) => setGapMs(Math.max(0, parseInt(e.target.value || '0')))} /></Field>
            <Field label="Format de sortie">
              <select className="select" value={format} onChange={(e) => setFormat(e.target.value)}>
                {['wav', 'flac', 'mp3', 'ogg', 'm4a', 'opus'].map((f) => <option key={f} value={f}>{f.toUpperCase()}</option>)}
              </select>
            </Field>
          </div>
          <Button variant="primary" size="lg" icon={<Combine size={17} />} loading={active} disabled={files.length === 0 || active} onClick={submit} className="is-block">
            {active ? 'Fusion en cours…' : `Fusionner ${files.length || ''} piste(s)`}
          </Button>
          {files.length > 0 && !active && <Button variant="ghost" size="sm" icon={<Trash2 size={14} />} onClick={() => { setFiles([]); setJob(null); }}>Vider la liste</Button>}
        </div>
      </Card>
      <JobStatus job={job} active={active} onCancel={cancel}>
        {result && <AudioPlayer src={result.url} filename={result.filename} subtitle={`${formatDuration(result.duration)} · ${result.sr} Hz · ${result.channels} canal(aux) · ${String(result.format).toUpperCase()}`} />}
      </JobStatus>
    </div>
  );
}

/* ---------------------------------------------------------------- process */
function ProcessTool() {
  const toast = useToast();
  const { job, active, result, run, cancel, setJob } = useToolJob();
  const [file, setFile] = useState<File | null>(null);
  const [operation, setOperation] = useState('convert');
  const [targetSr, setTargetSr] = useState(0);
  const [format, setFormat] = useState('wav');
  const [pitch, setPitch] = useState(0);
  const [gainDb, setGainDb] = useState(0);
  const [normalize, setNormalize] = useState(true);
  const [fadeMs, setFadeMs] = useState(0);

  const submit = () => {
    if (!file) {
      toast.info('Ajoutez un fichier audio');
      return;
    }
    const form = new FormData();
    form.append('file', file);
    form.append('operation', operation);
    form.append('target_sr', String(targetSr));
    form.append('output_format', format);
    form.append('pitch_shift', String(pitch));
    form.append('gain_db', String(gainDb));
    form.append('normalize', String(normalize));
    form.append('fade_ms', String(fadeMs));
    run('/api/tools/process', form, 'Traitement audio terminé');
  };

  return (
    <div className="convert-layout">
      <Card title="Traiter un audio" icon={<SlidersHorizontal size={17} />} subtitle="Conversion de format, rééchantillonnage, transposition, gain, normalisation et fondus">
        <div className="stack">
          <FileDrop accept={AUDIO_ACCEPT} files={file ? [file] : []} disabled={active} onFiles={(fs) => { setFile(fs[0]); if (!active) setJob(null); }} label="Déposez un fichier audio" />
          <div className="form-grid">
            <Field label="Opération">
              <select className="select" value={operation} onChange={(e) => {
                const op = e.target.value;
                setOperation(op);
                if (op === 'normalize') setNormalize(true);
                if (op === 'pitch') setTargetSr(targetSr || 0);
              }}>
                <option value="convert">Convertir / rééchantillonner</option>
                <option value="pitch">Transposer (pitch shift)</option>
                <option value="normalize">Normaliser à -1 dBFS</option>
                <option value="gain">Ajuster le gain</option>
                <option value="resample">Rééchantillonner uniquement</option>
              </select>
            </Field>
            <Field label="Fréquence cible">
              <select className="select" value={targetSr} onChange={(e) => setTargetSr(parseInt(e.target.value))}>
                <option value={0}>Conserver l’originale</option>
                {[16000, 22050, 24000, 32000, 40000, 44100, 48000, 96000].map((sr) => <option key={sr} value={sr}>{sr} Hz</option>)}
              </select>
            </Field>
            <Field label="Format de sortie">
              <select className="select" value={format} onChange={(e) => setFormat(e.target.value)}>
                {['wav', 'flac', 'mp3', 'ogg', 'm4a', 'opus'].map((f) => <option key={f} value={f}>{f.toUpperCase()}</option>)}
              </select>
            </Field>
            <Field label="Fondu entrée/sortie (ms)"><input className="input" type="number" min={0} step={50} value={fadeMs} onChange={(e) => setFadeMs(Math.max(0, parseInt(e.target.value || '0')))} /></Field>
          </div>
          {operation === 'pitch' && (
            <Slider label="Transposition" value={pitch} min={-24} max={24} step={0.5} onChange={setPitch} format={(v) => `${v > 0 ? '+' : ''}${v.toFixed(1)} demi-tons`} hint="Modifie la hauteur sans changer la durée (librosa, plus lent sur les longs fichiers)" />
          )}
          {operation === 'gain' && (
            <Slider label="Gain" value={gainDb} min={-24} max={24} step={0.5} onChange={setGainDb} format={(v) => `${v > 0 ? '+' : ''}${v.toFixed(1)} dB`} />
          )}
          <label className="row" style={{ fontSize: 13, color: 'var(--text-soft)' }}>
            <input type="checkbox" checked={normalize} disabled={operation === 'normalize'} onChange={(e) => setNormalize(e.target.checked)} />
            Normaliser le pic à -1 dBFS
          </label>
          <Button variant="primary" size="lg" icon={<Wand2 size={17} />} loading={active} disabled={!file || active} onClick={submit} className="is-block">
            {active ? 'Traitement en cours…' : 'Appliquer le traitement'}
          </Button>
        </div>
      </Card>
      <div className="stack">
        <JobStatus job={job} active={active} onCancel={cancel}>
          {result && <AudioPlayer src={result.url} filename={result.filename} subtitle={`${formatDuration(result.duration)} · ${result.sr} Hz · ${result.channels} canal(aux) · ${String(result.format).toUpperCase()}`} />}
        </JobStatus>
        {!job && (
          <Card title="Formats supportés" icon={<Volume2 size={17} />}>
            <div className="row-wrap">
              {['WAV', 'FLAC', 'MP3', 'OGG', 'M4A', 'OPUS'].map((f) => <Badge key={f} tone="neutral">{f}</Badge>)}
            </div>
            <p className="muted small" style={{ marginTop: 10 }}>
              Le décodage utilise FFmpeg (intégré au projet) et soundfile. Les fichiers longs sont traités sans saturation grâce au rééchantillonnage soxr.
            </p>
          </Card>
        )}
      </div>
    </div>
  );
}

/* -------------------------------------------------------------- analyze F0 */
function F0Tool() {
  const toast = useToast();
  const { job, active, result, run, cancel, setJob } = useToolJob();
  const [file, setFile] = useState<File | null>(null);
  const [method, setMethod] = useState('rmvpe');
  const [methods, setMethods] = useState<Record<string, boolean>>({});
  const [shift, setShift] = useState(0);

  useEffect(() => {
    apiGet('/api/f0/methods').then((res) => setMethods(res.methods || {})).catch(() => {});
  }, []);

  const submit = () => {
    if (!file) {
      toast.info('Ajoutez un fichier audio');
      return;
    }
    const form = new FormData();
    form.append('file', file);
    form.append('f0_method', method);
    form.append('pitch_shift', String(shift));
    run('/api/tools/analyze-f0', form, 'Analyse F0 terminée');
  };

  const chart = useMemo(() => {
    if (!result || !result.f0 || result.f0.length === 0) return null;
    const vals: number[] = result.f0.map((v: number) => Number(v));
    const times: number[] = result.times || [];
    const voiced = vals.filter((v) => v > 0);
    const maxF = voiced.length ? Math.max(...voiced) * 1.08 : 400;
    const minF = voiced.length ? Math.min(...voiced) * 0.9 : 50;
    const W = 640;
    const H = 230;
    const padL = 40;
    const padR = 12;
    const padT = 12;
    const padB = 24;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const n = vals.length;
    const x = (i: number) => padL + (n <= 1 ? plotW / 2 : (i / (n - 1)) * plotW);
    const y = (v: number) => padT + plotH - Math.max(0, Math.min(1, (v - minF) / (maxF - minF))) * plotH;
    const segments: { pts: string; color: string }[] = [];
    let cur: string[] = [];
    for (let i = 0; i < n; i++) {
      if (vals[i] > 0) {
        cur.push(`${x(i).toFixed(1)},${y(vals[i]).toFixed(1)}`);
      } else if (cur.length) {
        segments.push({ pts: cur.join(' '), color: '#2dd4bf' });
        cur = [];
      }
    }
    if (cur.length) segments.push({ pts: cur.join(' '), color: '#2dd4bf' });
    const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => Math.round(minF + (maxF - minF) * (1 - t)));
    return { W, H, padL, padR, padT, padB, plotW, plotH, n, x, y, segments, ticks, times, maxT: times.length ? times[times.length - 1] : 0, minF, maxF };
  }, [result]);

  return (
    <div className="convert-layout">
      <Card title="Analyser la hauteur (F0)" icon={<TrendingUp size={17} />} subtitle="Visualisez la courbe de hauteur détectée et ses statistiques — utile pour diagnostiquer un modèle ou choisir une transposition">
        <div className="stack">
          <FileDrop accept={AUDIO_ACCEPT} files={file ? [file] : []} disabled={active} onFiles={(fs) => { setFile(fs[0]); if (!active) setJob(null); }} label="Déposez un extrait vocal" hint="Extrait court recommandé (5–30 s) pour une analyse rapide" />
          <div className="form-grid">
            <Field label="Méthode d’extraction">
              <select className="select" value={method} onChange={(e) => setMethod(e.target.value)}>
                {Object.entries(methods).filter(([, ok]) => ok).map(([k]) => <option key={k} value={k}>{k.toUpperCase()}</option>)}
              </select>
            </Field>
            <Field label="Transposition testée (demi-tons)">
              <div className="pitch-control">
                <Button variant="ghost" size="sm" onClick={() => setShift(Math.max(-24, shift - 1))}>−</Button>
                <input className="input" type="number" min={-24} max={24} value={shift} onChange={(e) => setShift(Math.max(-24, Math.min(24, parseInt(e.target.value || '0'))))} />
                <Button variant="ghost" size="sm" onClick={() => setShift(Math.min(24, shift + 1))}>+</Button>
              </div>
            </Field>
          </div>
          <Button variant="primary" size="lg" icon={<Activity size={17} />} loading={active} disabled={!file || active} onClick={submit} className="is-block">
            {active ? 'Analyse en cours…' : 'Analyser la hauteur'}
          </Button>
        </div>
      </Card>
      <div className="stack">
        <JobStatus job={job} active={active} onCancel={cancel}>
          {result && chart && (
            <>
              <div className="row-wrap">
                <Badge tone="success">Médiane {result.stats.median_hz} Hz</Badge>
                <Badge tone="info">Moyenne {result.stats.mean_hz} Hz</Badge>
                <Badge tone="neutral">5–95% : {result.stats.min_hz}–{result.stats.max_hz} Hz</Badge>
                <Badge tone={result.stats.voiced_ratio > 0.3 ? 'success' : 'warn'}>{Math.round(result.stats.voiced_ratio * 100)} % voisé</Badge>
                <Badge tone="violet">{result.method.toUpperCase()}</Badge>
              </div>
              <div style={{ border: '1px solid var(--border)', borderRadius: 12, background: 'rgba(7,11,16,0.4)', padding: '8px 6px 4px' }}>
                <svg className="f0-chart" viewBox={`0 0 ${chart.W} ${chart.H}`} preserveAspectRatio="none" role="img" aria-label="Courbe F0">
                  {[0, 0.25, 0.5, 0.75, 1].map((t, i) => (
                    <g key={t}>
                      <line x1={chart.padL} x2={chart.W - chart.padR} y1={chart.padT + t * chart.plotH} y2={chart.padT + t * chart.plotH} stroke="rgba(148,163,184,0.12)" />
                      <text x={chart.padL - 6} y={chart.padT + t * chart.plotH + 4} textAnchor="end" fontSize={9} fill="#6b7c93">{chart.ticks[i]} Hz</text>
                    </g>
                  ))}
                  {chart.segments.map((s, i) => (
                    <polyline key={i} points={s.pts} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
                  ))}
                  <text x={chart.padL} y={chart.H - 6} fontSize={9} fill="#6b7c93">0 s</text>
                  <text x={chart.W - chart.padR} y={chart.H - 6} textAnchor="end" fontSize={9} fill="#6b7c93">{chart.maxT.toFixed(1)} s</text>
                </svg>
              </div>
              <div className="muted small">Les zones sans courbe correspondent aux silences ou sons non voisés (F0 = 0).</div>
            </>
          )}
        </JobStatus>
        {!job && (
          <Card title="À propos de la F0" icon={<Gauge size={17} />}>
            <p className="muted small">
              La fréquence fondamentale (F0) mesure la hauteur de la voix en hertz. RMVPE est la méthode la plus fiable pour la parole et le chant ; PM/YIN servent de secours rapide. Une voix parlée typique se situe entre 80 et 300 Hz.
            </p>
          </Card>
        )}
      </div>
    </div>
  );
}

export default function Tools() {
  const [tab, setTab] = useState('split');
  return (
    <div className="page-stack">
      <div className="toolbar">
        <Tabs
          tabs={[
            { id: 'split', label: 'Découpe', icon: <Scissors size={15} /> },
            { id: 'merge', label: 'Fusion audio', icon: <Combine size={15} /> },
            { id: 'process', label: 'Traitement audio', icon: <SlidersHorizontal size={15} /> },
            { id: 'f0', label: 'Analyse F0', icon: <TrendingUp size={15} /> },
          ]}
          value={tab}
          onChange={setTab}
        />
        <span className="muted small">Tous les traitements s’exécutent en arrière-plan et sont enregistrés dans « Fichiers ».</span>
      </div>
      {tab === 'split' && <SplitTool />}
      {tab === 'merge' && <MergeTool />}
      {tab === 'process' && <ProcessTool />}
      {tab === 'f0' && <F0Tool />}
    </div>
  );
}
