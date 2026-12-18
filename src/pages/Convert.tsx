import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import {
  AudioLines,
  Boxes,
  CircleStop,
  Download,
  FileAudio,
  Files,
  Gauge,
  Info,
  Layers,
  Music2,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Wand2,
} from 'lucide-react';
import {
  AUDIO_ACCEPT,
  apiGet,
  apiPostForm,
  cancelJob,
  errorMessage,
  fileUrl,
  isJobActive,
  Job,
  watchJob,
} from '../api';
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
  Tabs,
  formatBytes,
  formatDuration,
  useToast,
} from '../components/ui';

interface ParamsState {
  speaker_id: number;
  pitch: number;
  f0_method: string;
  index_rate: number;
  rms_mix_rate: number;
  protect: number;
  formant: number;
  resample_sr: number;
  filter_radius: number;
  output_format: string;
  seed: string;
}

const DEFAULT_PARAMS: ParamsState = {
  speaker_id: 0,
  pitch: 0,
  f0_method: 'rmvpe',
  index_rate: 0.75,
  rms_mix_rate: 1.0,
  protect: 0.33,
  formant: 0.0,
  resample_sr: 0,
  filter_radius: 3,
  output_format: 'wav',
  seed: '',
};

export default function Convert() {
  const toast = useToast();
  const [search] = useSearchParams();
  const [models, setModels] = useState<any[]>([]);
  const [indices, setIndices] = useState<any[]>([]);
  const [f0Methods, setF0Methods] = useState<Record<string, boolean>>({});
  const [defaults, setDefaults] = useState<any>({ default_f0_method: 'rmvpe', output_format: 'wav' });
  const [loading, setLoading] = useState(true);

  const [mode, setMode] = useState<'single' | 'batch'>('single');
  const [modelId, setModelId] = useState<string>('');
  const [indexFile, setIndexFile] = useState<string>('');
  const [params, setParams] = useState<ParamsState>(DEFAULT_PARAMS);
  const [singleFile, setSingleFile] = useState<File | null>(null);
  const [batchFiles, setBatchFiles] = useState<File[]>([]);
  const [makeZip, setMakeZip] = useState(true);

  const [job, setJob] = useState<Job | null>(null);
  const [showLogs, setShowLogs] = useState(false);
  const abortRef = useRef<{ aborted: boolean } | null>(null);
  const pollRef = useRef<number | null>(null);

  const loadAll = async () => {
    setLoading(true);
    try {
      const [m, ix, f0, st] = await Promise.all([
        apiGet('/api/models'),
        apiGet('/api/indices'),
        apiGet('/api/f0/methods'),
        apiGet('/api/settings'),
      ]);
      const validModels = (m.models || []).filter((x: any) => x.valid);
      setModels(validModels);
      setIndices(ix.indices || []);
      setF0Methods(f0.methods || {});
      const d = {
        default_f0_method: f0.default || st.settings?.default_f0_method || 'rmvpe',
        output_format: st.settings?.output_format || 'wav',
      };
      setDefaults(d);
      const requested = search.get('model');
      const initial = (requested && validModels.find((x: any) => x.id === requested)) || validModels[0];
      if (initial) {
        setModelId((prev) => prev || initial.id);
        setParams((p) => ({
          ...p,
          f0_method: f0.methods?.[d.default_f0_method] ? d.default_f0_method : Object.keys(f0.methods || {}).find((k) => f0.methods[k]) || 'rmvpe',
          output_format: d.output_format,
        }));
      }
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadAll();
    return () => {
      if (abortRef.current) abortRef.current.aborted = true;
      if (pollRef.current) window.clearTimeout(pollRef.current);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const selectedModel = useMemo(() => models.find((m) => m.id === modelId) || null, [models, modelId]);

  useEffect(() => {
    if (!selectedModel) return;
    setParams((p) => ({ ...p, speaker_id: Math.min(p.speaker_id, Math.max(0, (selectedModel.n_spk || 1) - 1)) }));
    const autoIndex = selectedModel.index_path ? String(selectedModel.index_path).split(/[\\/]/).pop() : '';
    setIndexFile(autoIndex || '');
  }, [modelId]);

  const setP = <K extends keyof ParamsState>(key: K, value: ParamsState[K]) => setParams((p) => ({ ...p, [key]: value }));
  const active = isJobActive(job);
  const result = job?.status === 'completed' ? job.result : null;

  const buildForm = (single?: File) => {
    if (!modelId) throw new Error('Sélectionnez un modèle');
    if (indexFile && params.index_rate <= 0) {
      // still send index, backend ignores it when index_rate is 0
    }
    const form = new FormData();
    if (single) form.append('file', single);
    if (mode === 'single') {
      form.append('model_id', modelId);
      form.append('index_file', indexFile);
      form.append('speaker_id', String(params.speaker_id));
      form.append('pitch', String(params.pitch));
      form.append('f0_method', params.f0_method);
      form.append('index_rate', String(params.index_rate));
      form.append('rms_mix_rate', String(params.rms_mix_rate));
      form.append('protect', String(params.protect));
      form.append('formant', String(params.formant));
      form.append('resample_sr', String(params.resample_sr));
      form.append('filter_radius', String(params.filter_radius));
      form.append('output_format', params.output_format);
      form.append('seed', params.seed);
    } else {
      form.append('make_zip', String(makeZip));
      form.append(
        'params_json',
        JSON.stringify({
          model_id: modelId,
          index_file: indexFile,
          speaker_id: params.speaker_id,
          pitch: params.pitch,
          f0_method: params.f0_method,
          index_rate: params.index_rate,
          rms_mix_rate: params.rms_mix_rate,
          protect: params.protect,
          formant: params.formant,
          resample_sr: params.resample_sr,
          filter_radius: params.filter_radius,
          output_format: params.output_format,
          seed: params.seed,
        }),
      );
    }
    return form;
  };

  const trackJob = async (jobId: string) => {
    const controller = { aborted: false };
    abortRef.current = controller;
    try {
      const finished = await watchJob(
        jobId,
        (j) => setJob(j),
        { interval: 800, logs: 250, signal: controller },
      );
      setJob(finished);
      if (finished.status === 'completed') {
        toast.success(mode === 'single' ? 'Conversion terminée' : 'Lot de conversions terminé');
      } else if (finished.status === 'failed') {
        toast.error(finished.error || 'La conversion a échoué');
      }
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const submitSingle = async () => {
    if (!singleFile) {
      toast.info('Ajoutez d’abord un fichier audio');
      return;
    }
    try {
      setShowLogs(false);
      const res = await apiPostForm('/api/convert', buildForm(singleFile));
      setJob(res.job);
      await trackJob(res.job.id);
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const submitBatch = async () => {
    if (batchFiles.length === 0) {
      toast.info('Ajoutez au moins un fichier audio');
      return;
    }
    try {
      setShowLogs(false);
      const form = buildForm();
      for (const f of batchFiles) form.append('files', f);
      const res = await apiPostForm('/api/convert/batch', form);
      setJob(res.job);
      await trackJob(res.job.id);
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const handleCancel = async () => {
    if (!job) return;
    try {
      await cancelJob(job.id);
      toast.info('Annulation demandée…');
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const resetResult = () => {
    if (active) return;
    setJob(null);
  };

  if (loading) {
    return (
      <div className="page-stack">
        <Card><div className="muted">Chargement des modèles…</div></Card>
      </div>
    );
  }

  if (models.length === 0) {
    return (
      <EmptyState
        icon={<Boxes size={26} />}
        title="Aucun modèle utilisable"
        description="Pour convertir une voix, installez un modèle RVC (.pth ou .onnx) ou entraînez le vôtre. Les ressources HuBERT/RMVPE sont aussi nécessaires."
        action={
          <div className="row-wrap">
            <Link className="btn btn-primary btn-md" to="/models">Ouvrir les modèles</Link>
            <Link className="btn btn-secondary btn-md" to="/resources">Installer les ressources</Link>
          </div>
        }
      />
    );
  }

  const seedLen = job?.logs_count || 0;

  return (
    <div className="page-stack">
      <div className="row-between" style={{ flexWrap: 'wrap', gap: 10 }}>
        <Tabs
          tabs={[
            { id: 'single', label: 'Fichier unique', icon: <FileAudio size={15} /> },
            { id: 'batch', label: 'Lot de fichiers', icon: <Files size={15} /> },
          ]}
          value={mode}
          onChange={(v) => {
            if (active) return;
            setMode(v as 'single' | 'batch');
            setJob(null);
          }}
        />
        <div className="row-wrap">
          <Badge tone="neutral">{models.length} modèle(s) prêt(s)</Badge>
          {selectedModel && (
            <Badge tone={selectedModel.kind === 'onnx' ? 'warn' : 'success'}>
              {selectedModel.kind.toUpperCase()} · {selectedModel.version?.toUpperCase()} · {selectedModel.sr ? `${selectedModel.sr / 1000} kHz` : ''}
            </Badge>
          )}
        </div>
      </div>

      <div className="convert-layout">
        <div className="stack">
          <Card title="Modèle & index" icon={<Sparkles size={17} />} subtitle="Choisissez la voix cible et l’index de similarité associé">
            <div className="stack">
              <Field label="Modèle RVC">
                <select className="select" value={modelId} onChange={(e) => setModelId(e.target.value)} disabled={active}>
                  {models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.display_name} — {m.version?.toUpperCase()} {m.sr ? `${m.sr / 1000}k` : ''} {m.f0 ? 'F0' : 'noF0'} ({m.kind.toUpperCase()})
                    </option>
                  ))}
                </select>
              </Field>
              {selectedModel && (
                <div className="row-wrap">
                  <Badge tone={selectedModel.favorite ? 'warn' : 'neutral'}>{selectedModel.favorite ? '★ Favori' : selectedModel.filename}</Badge>
                  <Badge tone="info">{selectedModel.n_spk} locuteur(s)</Badge>
                  {selectedModel.emb_channels && <Badge tone="violet">HuBERT {selectedModel.emb_channels}</Badge>}
                  <span className="muted small">{selectedModel.info}</span>
                </div>
              )}
              {(selectedModel?.n_spk || 1) > 1 && (
                <Field label="Locuteur cible" hint="Sélectionnez la voix dans un modèle multi-locuteurs">
                  <select className="select" value={params.speaker_id} onChange={(e) => setP('speaker_id', parseInt(e.target.value))} disabled={active}>
                    {(selectedModel.speakers || []).map((sp: any, i: number) => (
                      <option key={i} value={sp.id ?? i}>
                        {sp.name || `Locuteur ${i}`} (#{sp.id ?? i})
                      </option>
                    ))}
                  </select>
                </Field>
              )}
              <Field label="Index FAISS (similarité)" hint="Améliore la ressemblance avec la voix d’origine. Laissez « Aucun » si vous n’avez pas d’index.">
                <select className="select" value={indexFile} onChange={(e) => setIndexFile(e.target.value)} disabled={active}>
                  <option value="">Aucun index</option>
                  {indices.map((ix) => (
                    <option key={ix.filename} value={ix.filename}>
                      {ix.filename} · {formatBytes(ix.size_bytes)}
                    </option>
                  ))}
                </select>
              </Field>
            </div>
          </Card>

          <Card title="Paramètres de conversion" icon={<SlidersHorizontal size={17} />}
            actions={
              <Button
                variant="ghost"
                size="sm"
                icon={<RotateCcw size={14} />}
                disabled={active}
                onClick={() =>
                  setParams({
                    ...DEFAULT_PARAMS,
                    f0_method: f0Methods[defaults.default_f0_method] ? defaults.default_f0_method : DEFAULT_PARAMS.f0_method,
                    output_format: defaults.output_format || 'wav',
                  })
                }
              >
                Réinitialiser
              </Button>
            }
          >
            <div className="stack">
              <div className="params-grid">
                <Field label="Transposition (demi-tons)" hint="+12 = une octave plus haut, -12 = plus bas">
                  <div className="pitch-control">
                    <IconButton title="-1" onClick={() => setP('pitch', Math.max(-48, params.pitch - 1))} disabled={active}>−</IconButton>
                    <input
                      className="input"
                      type="number"
                      min={-48}
                      max={48}
                      value={params.pitch}
                      disabled={active}
                      onChange={(e) => setP('pitch', Math.max(-48, Math.min(48, parseInt(e.target.value || '0'))))}
                    />
                    <IconButton title="+1" onClick={() => setP('pitch', Math.min(48, params.pitch + 1))} disabled={active}>+</IconButton>
                    <Button variant="ghost" size="sm" disabled={active} onClick={() => setP('pitch', 0)}>0</Button>
                  </div>
                </Field>
                <Field label="Méthode F0 (hauteur)" hint="RMVPE = meilleure qualité, plus lent sur CPU">
                  <select className="select" value={params.f0_method} onChange={(e) => setP('f0_method', e.target.value)} disabled={active}>
                    {Object.entries(f0Methods)
                      .filter(([, ok]) => ok)
                      .map(([k]) => (
                        <option key={k} value={k}>
                          {k === 'rmvpe' ? 'RMVPE (recommandé)' : k === 'pm' ? 'PM (rapide, fallback)' : k === 'harvest' ? 'Harvest (précis)' : k.toUpperCase()}
                        </option>
                      ))}
                  </select>
                </Field>
                <Field label="Formation (facteur de forme)" hint="Décalage des formants en demi-tons (0 = naturel)">
                  <div className="pitch-control">
                    <input
                      className="input"
                      type="number"
                      step={0.5}
                      min={-12}
                      max={12}
                      value={params.formant}
                      disabled={active}
                      onChange={(e) => setP('formant', Math.max(-12, Math.min(12, parseFloat(e.target.value || '0'))))}
                    />
                    <Button variant="ghost" size="sm" disabled={active} onClick={() => setP('formant', 0)}>0</Button>
                    <span className="muted small">{params.formant > 0 ? 'voix plus claire' : params.formant < 0 ? 'voix plus grave' : 'neutre'}</span>
                  </div>
                </Field>
                <Field label="Fréquence de sortie" hint="Rééchantillonne le résultat final">
                  <select className="select" value={params.resample_sr} onChange={(e) => setP('resample_sr', parseInt(e.target.value))} disabled={active}>
                    <option value={0}>Automatique (celle du modèle)</option>
                    {[16000, 24000, 32000, 40000, 44100, 48000].map((sr) => (
                      <option key={sr} value={sr}>{sr / 1000} kHz</option>
                    ))}
                  </select>
                </Field>
              </div>

              <div className="divider" />

              <Slider label="Index rate (recherche de similarité)" value={params.index_rate} min={0} max={1} step={0.01} disabled={active || !indexFile} onChange={(v) => setP('index_rate', v)} format={(v) => v.toFixed(2)} hint={!indexFile ? 'Sélectionnez un index pour l’activer' : '0 = ignore l’index, 1 = utilise pleinement l’index'} />
              <Slider label="RMS mix rate (enveloppe de volume)" value={params.rms_mix_rate} min={0} max={1} step={0.01} disabled={active} onChange={(v) => setP('rms_mix_rate', v)} format={(v) => v.toFixed(2)} hint="0 = volume du modèle, 1 = volume de l’audio d’origine" />
              <Slider label="Protection des consonnes / souffles" value={params.protect} min={0} max={0.5} step={0.01} disabled={active} onChange={(v) => setP('protect', v)} format={(v) => v.toFixed(2)} hint="Réduit les artefacts sur les sons non voisés (0 = désactivé)" />

              <Collapse title="Options avancées" icon={<Gauge size={15} />}>
                <div className="form-grid">
                  <Field label="Format de sortie">
                    <select className="select" value={params.output_format} onChange={(e) => setP('output_format', e.target.value)} disabled={active}>
                      {['wav', 'flac', 'mp3', 'ogg', 'm4a', 'opus'].map((f) => (
                        <option key={f} value={f}>{f.toUpperCase()}</option>
                      ))}
                    </select>
                  </Field>
                  <Field label="Rayon du filtre médian F0" hint="Lissage de la courbe de hauteur (0–7)">
                    <input className="input" type="number" min={0} max={7} value={params.filter_radius} disabled={active} onChange={(e) => setP('filter_radius', Math.max(0, Math.min(7, parseInt(e.target.value || '3'))))} />
                  </Field>
                  <Field label="Graine aléatoire (optionnel)" hint="Pour des résultats reproductibles">
                    <input className="input" placeholder="Aléatoire" value={params.seed} disabled={active} onChange={(e) => setP('seed', e.target.value.replace(/[^0-9-]/g, ''))} />
                  </Field>
                </div>
              </Collapse>
            </div>
          </Card>
        </div>

        <div className="stack">
          <Card
            title={mode === 'single' ? 'Audio à convertir' : 'Fichiers du lot'}
            icon={mode === 'single' ? <Music2 size={17} /> : <Layers size={17} />}
            subtitle={mode === 'single' ? 'Importez un enregistrement (voix, chant, doublage…)' : 'Convertissez jusqu’à 200 fichiers avec les mêmes réglages'}
          >
            <div className="stack">
              {mode === 'single' ? (
                <>
                  <FileDrop
                    accept={AUDIO_ACCEPT}
                    files={singleFile ? [singleFile] : []}
                    disabled={active}
                    onFiles={(fs) => {
                      setSingleFile(fs[0]);
                      if (!active) setJob(null);
                    }}
                    label={singleFile ? 'Remplacer le fichier audio' : 'Déposez votre audio ici'}
                  />
                  {singleFile && (
                    <div className="row-wrap">
                      <Badge tone="info">{formatBytes(singleFile.size)}</Badge>
                      <IconButton title="Retirer" className="is-danger" disabled={active} onClick={() => { setSingleFile(null); setJob(null); }}>
                        <Trash2 size={15} />
                      </IconButton>
                    </div>
                  )}
                  <Button variant="primary" size="lg" icon={<Play size={17} />} loading={active} disabled={!singleFile || active} onClick={submitSingle} className="is-block">
                    {active ? 'Conversion en cours…' : 'Lancer la conversion'}
                  </Button>
                </>
              ) : (
                <>
                  <FileDrop
                    accept={AUDIO_ACCEPT}
                    multiple
                    files={batchFiles}
                    disabled={active}
                    onFiles={(fs) => setBatchFiles((prev) => [...prev, ...fs])}
                    label="Déposez un ou plusieurs audios ici"
                    hint="Cliquez ou déposez plusieurs fichiers · les résultats seront regroupés dans une archive ZIP"
                  />
                  {batchFiles.length > 0 && (
                    <>
                      <div className="row-wrap">
                        <Badge tone="info">{batchFiles.length} fichier(s)</Badge>
                        <Badge tone="neutral">{formatBytes(batchFiles.reduce((s, f) => s + f.size, 0))}</Badge>
                        <Button variant="ghost" size="sm" icon={<Trash2 size={14} />} disabled={active} onClick={() => { setBatchFiles([]); setJob(null); }}>
                          Vider la liste
                        </Button>
                      </div>
                      <div className="stack-sm" style={{ maxHeight: 190, overflowY: 'auto' }}>
                        {batchFiles.map((f, i) => (
                          <div className="file-chip-wrap" key={`${f.name}-${i}`}>
                            <FileAudio size={13} />
                            <span className="name">{f.name}</span>
                            <IconButton title="Retirer" className="is-danger" disabled={active} onClick={() => setBatchFiles((prev) => prev.filter((_, idx) => idx !== i))}>
                              <Trash2 size={13} />
                            </IconButton>
                          </div>
                        ))}
                      </div>
                    </>
                  )}
                  <label className="row" style={{ gap: 8, fontSize: 13, color: 'var(--text-soft)' }}>
                    <input type="checkbox" checked={makeZip} disabled={active} onChange={(e) => setMakeZip(e.target.checked)} />
                    Créer une archive ZIP avec tous les résultats
                  </label>
                  <Button variant="primary" size="lg" icon={<Play size={17} />} loading={active} disabled={batchFiles.length === 0 || active} onClick={submitBatch} className="is-block">
                    {active ? 'Lot en cours…' : `Convertir ${batchFiles.length || ''} fichier(s)`}
                  </Button>
                </>
              )}
              {params.f0_method === 'rmvpe' && (
                <div className="muted small">
                  <Info size={13} style={{ verticalAlign: -2, marginRight: 4 }} />
                  Sur CPU, une conversion prend plusieurs fois la durée de l’audio. Vous pouvez changer de page : la tâche continue en arrière-plan.
                </div>
              )}
            </div>
          </Card>

          {job && (
            <Card
              title="Progression & résultat"
              icon={<Wand2 size={17} />}
              actions={
                active ? (
                  <Button variant="danger" size="sm" icon={<CircleStop size={14} />} onClick={handleCancel}>
                    Annuler
                  </Button>
                ) : (
                  <Button variant="ghost" size="sm" icon={<RotateCcw size={14} />} onClick={resetResult}>
                    Effacer
                  </Button>
                )
              }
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
                {job.status === 'failed' && <Notice tone="danger">{job.error || 'Erreur inconnue'}</Notice>}

                {job.status === 'completed' && result && mode === 'single' && (
                  <>
                    <AudioPlayer
                      src={result.url}
                      filename={result.filename}
                      subtitle={`${formatDuration(result.duration)} · ${result.sr} Hz · pic ${result.peak ?? '—'} · RTF ${result.metrics?.rtf ?? '—'} · ${result.metrics?.elapsed ?? '—'} s`}
                    />
                    <div className="row-wrap">
                      <Badge tone="neutral">Entrée : {result.input?.filename}</Badge>
                      <Badge tone="success">{formatDuration(result.duration)}</Badge>
                      <Badge tone="info">{result.sr} Hz</Badge>
                      <Badge tone="violet">{String(result.format || '').toUpperCase()}</Badge>
                      {result.metrics?.index_used && <Badge tone="warn">Index utilisé</Badge>}
                    </div>
                  </>
                )}

                {job.status === 'completed' && result && mode === 'batch' && (
                  <>
                    <div className="row-wrap">
                      <Badge tone="success">{result.succeeded} réussi(s)</Badge>
                      {result.failed > 0 && <Badge tone="danger">{result.failed} échec(s)</Badge>}
                      <Badge tone="neutral">{result.total} fichier(s) au total</Badge>
                      {result.zip && (
                        <a className="btn btn-soft btn-sm" href={fileUrl(result.zip.url)} download={result.zip.filename}>
                          <Download size={14} /> Archive ZIP ({formatBytes(result.zip.size_bytes)})
                        </a>
                      )}
                    </div>
                    <div className="result-list">
                      {(result.items || []).map((it: any) => (
                        <AudioPlayer
                          key={it.rel_path}
                          compact
                          src={it.url}
                          filename={it.filename}
                          subtitle={`Source : ${it.input_name} · ${formatDuration(it.duration)} · ${it.sr} Hz`}
                        />
                      ))}
                    </div>
                    {result.errors && result.errors.length > 0 && (
                      <Notice tone="warn">
                        <strong>{result.errors.length} fichier(s) en erreur :</strong>
                        <ul style={{ margin: '4px 0 0', paddingLeft: 18 }}>
                          {result.errors.map((e: any, i: number) => (
                            <li key={i}>
                              {e.filename} — {e.error}
                            </li>
                          ))}
                        </ul>
                      </Notice>
                    )}
                  </>
                )}

                {job.logs && job.logs.length > 0 && (
                  <div>
                    <Button variant="ghost" size="sm" onClick={() => setShowLogs((v) => !v)}>
                      {showLogs ? 'Masquer le journal' : `Afficher le journal (${seedLen} lignes)`}
                    </Button>
                    {showLogs && (
                      <div style={{ marginTop: 8 }}>
                        <LogView lines={job.logs} maxHeight={220} />
                      </div>
                    )}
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
