import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AudioLines,
  CircleStop,
  Gauge,
  Headphones,
  Info,
  Mic,
  MicOff,
  Play,
  Radio,
  RefreshCw,
  SlidersHorizontal,
  Sparkles,
  Timer,
  TriangleAlert,
  Volume2,
  Waves,
} from 'lucide-react';
import { apiGet, errorMessage, wsUrl } from '../api';
import {
  Badge,
  Button,
  Card,
  Collapse,
  EmptyState,
  Field,
  Notice,
  Slider,
  Toggle,
  cls,
  useToast,
} from '../components/ui';

type Phase = 'idle' | 'connecting' | 'ready' | 'live' | 'error';

interface RtParams {
  speaker_id: number;
  pitch: number;
  f0_method: string;
  index_rate: number;
  rms_mix_rate: number;
  protect: number;
  formant: number;
  input_gain: number;
  output_gain: number;
  silent_threshold: number;
  block_ms: number;
  crossfade_ms: number;
  context_ms: number;
  output_sr: number;
  monitor: boolean;
}

const DEFAULT_RT: RtParams = {
  speaker_id: 0,
  pitch: 0,
  f0_method: 'rmvpe',
  index_rate: 0.75,
  rms_mix_rate: 0.25,
  protect: 0.33,
  formant: 0,
  input_gain: 1,
  output_gain: 1,
  silent_threshold: 0.003,
  block_ms: 400,
  crossfade_ms: 60,
  context_ms: 120,
  output_sr: 48000,
  monitor: true,
};

const WORKLET_CODE = `
class CaptureProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (input && input[0] && input[0].length) {
      const copy = new Float32Array(input[0].length);
      copy.set(input[0]);
      this.port.postMessage(copy, [copy.buffer]);
    }
    return true;
  }
}
registerProcessor('rvc-capture-processor', CaptureProcessor);
`;

const RECENT_STATS_KEY = 'rvc.realtime.defaults';

export default function Realtime() {
  const toast = useToast();
  const [models, setModels] = useState<any[]>([]);
  const [indices, setIndices] = useState<any[]>([]);
  const [f0Methods, setF0Methods] = useState<Record<string, boolean>>({});
  const [loading, setLoading] = useState(true);
  const [modelId, setModelId] = useState('');
  const [indexFile, setIndexFile] = useState('');
  const [params, setParams] = useState<RtParams>(DEFAULT_RT);
  const [phase, setPhase] = useState<Phase>('idle');
  const [statusText, setStatusText] = useState('Prêt à démarrer');
  const [errorText, setErrorText] = useState('');
  const [stats, setStats] = useState<any>(null);
  const [inputLevel, setInputLevel] = useState(0);
  const [outputLevel, setOutputLevel] = useState(0);
  const [modelInfo, setModelInfo] = useState<any>(null);
  const [outSr, setOutSr] = useState(48000);
  const [monitoring, setMonitoring] = useState(true);
  const [showLogs, setShowLogs] = useState(false);
  const [events, setEvents] = useState<string[]>([]);

  const wsRef = useRef<WebSocket | null>(null);
  const captureCtxRef = useRef<AudioContext | null>(null);
  const playbackCtxRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const workletRef = useRef<AudioWorkletNode | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const muteGainRef = useRef<GainNode | null>(null);
  const monitorGainRef = useRef<GainNode | null>(null);
  const pendingInputRef = useRef<Float32Array>(new Float32Array(0));
  const nextPlayTimeRef = useRef(0);
  const levelTickRef = useRef(0);
  const outLevelRef = useRef(0);
  const phaseRef = useRef<Phase>('idle');
  const paramsRef = useRef<RtParams>(DEFAULT_RT);
  const modelIdRef = useRef('');
  const indexFileRef = useRef('');
  const outSrRef = useRef(48000);
  const monitorRef = useRef(true);

  phaseRef.current = phase;
  paramsRef.current = params;
  modelIdRef.current = modelId;
  indexFileRef.current = indexFile;
  outSrRef.current = outSr;
  monitorRef.current = monitoring;

  const addEvent = useCallback((msg: string) => {
    const line = `${new Date().toLocaleTimeString()} · ${msg}`;
    setEvents((prev) => [...prev.slice(-199), line]);
  }, []);

  useEffect(() => {
    (async () => {
      try {
        const [m, ix, f0, st] = await Promise.all([apiGet('/api/models'), apiGet('/api/indices'), apiGet('/api/f0/methods'), apiGet('/api/settings')]);
        const valid = (m.models || []).filter((x: any) => x.valid);
        setModels(valid);
        setIndices(ix.indices || []);
        setF0Methods(f0.methods || {});
        if (valid[0]) setModelId(valid[0].id);
        try {
          const stored = JSON.parse(localStorage.getItem(RECENT_STATS_KEY) || '{}');
          setParams((p) => ({
            ...p,
            ...stored,
            f0_method: stored.f0_method && f0.methods?.[stored.f0_method] ? stored.f0_method : f0.methods?.[st.default_f0_method] ? st.default_f0_method : p.f0_method,
          }));
        } catch {
          // ignore
        }
      } catch (err) {
        toast.error(errorMessage(err));
      } finally {
        setLoading(false);
      }
    })();
    return () => {
      cleanupAll();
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

  const setP = <K extends keyof RtParams>(key: K, value: RtParams[K]) => {
    setParams((prev) => {
      const next = { ...prev, [key]: value };
      if (key === 'block_ms' || key === 'crossfade_ms' || key === 'context_ms') {
        try {
          localStorage.setItem(RECENT_STATS_KEY, JSON.stringify(next));
        } catch {}
      }
      if (phaseRef.current === 'live' && wsRef.current?.readyState === WebSocket.OPEN) {
        // Stream-compatible parameters can be applied live without restarting.
        if (['speaker_id', 'pitch', 'f0_method', 'index_rate', 'rms_mix_rate', 'protect', 'formant', 'input_gain', 'output_gain', 'silent_threshold'].includes(key as string)) {
          const payload: any = { ...next };
          delete payload.block_ms;
          delete payload.crossfade_ms;
          delete payload.context_ms;
          delete payload.output_sr;
          delete payload.monitor;
          wsRef.current.send(JSON.stringify({ type: 'config', config: payload }));
        }
      }
      return next;
    });
  };

  const cleanupAudio = () => {
    try {
      streamRef.current?.getTracks().forEach((t) => t.stop());
    } catch {}
    streamRef.current = null;
    try {
      workletRef.current?.disconnect();
      processorRef.current?.disconnect();
      muteGainRef.current?.disconnect();
    } catch {}
    workletRef.current = null;
    processorRef.current = null;
    muteGainRef.current = null;
    try {
      if (captureCtxRef.current && captureCtxRef.current.state !== 'closed') captureCtxRef.current.close();
    } catch {}
    captureCtxRef.current = null;
    try {
      if (playbackCtxRef.current && playbackCtxRef.current.state !== 'closed') playbackCtxRef.current.close();
    } catch {}
    playbackCtxRef.current = null;
    monitorGainRef.current = null;
    nextPlayTimeRef.current = 0;
    pendingInputRef.current = new Float32Array(0);
    setInputLevel(0);
    setOutputLevel(0);
  };

  const cleanupAll = () => {
    try {
      wsRef.current?.close();
    } catch {}
    wsRef.current = null;
    cleanupAudio();
    phaseRef.current = 'idle';
    setPhase('idle');
  };

  const ensurePlayback = async (): Promise<AudioContext> => {
    if (playbackCtxRef.current && playbackCtxRef.current.state !== 'closed') {
      if (playbackCtxRef.current.state === 'suspended') await playbackCtxRef.current.resume();
      return playbackCtxRef.current;
    }
    const ctx = new AudioContext({ latencyHint: 'interactive' });
    const gain = ctx.createGain();
    gain.gain.value = monitorRef.current ? 1 : 0;
    gain.connect(ctx.destination);
    playbackCtxRef.current = ctx;
    monitorGainRef.current = gain;
    nextPlayTimeRef.current = 0;
    if (ctx.state === 'suspended') await ctx.resume();
    return ctx;
  };

  const enqueueAudio = async (floatData: Float32Array<ArrayBuffer>) => {
    const sr = outSrRef.current || 48000;
    // Output level estimation.
    let sum = 0;
    for (let i = 0; i < floatData.length; i++) sum += floatData[i] * floatData[i];
    const rms = Math.sqrt(sum / Math.max(1, floatData.length));
    outLevelRef.current = outLevelRef.current * 0.7 + rms * 0.3;
    if (!monitorRef.current) return;
    try {
      const ctx = await ensurePlayback();
      const buf = ctx.createBuffer(1, floatData.length, sr);
      buf.copyToChannel(floatData, 0);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(monitorGainRef.current!);
      const now = ctx.currentTime;
      // Keep a small jitter buffer; resynchronise if the schedule has drifted too far.
      if (nextPlayTimeRef.current < now + 0.01 || nextPlayTimeRef.current > now + 0.75) {
        nextPlayTimeRef.current = now + 0.045;
      }
      src.start(nextPlayTimeRef.current);
      nextPlayTimeRef.current += buf.duration;
    } catch {
      // Playback failures must not interrupt streaming.
    }
  };

  const startCapture = async (ws: WebSocket) => {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      },
      video: false,
    });
    streamRef.current = stream;
    let ctx: AudioContext;
    try {
      ctx = new AudioContext({ sampleRate: 16000, latencyHint: 'interactive' });
    } catch {
      ctx = new AudioContext();
    }
    captureCtxRef.current = ctx;
    if (ctx.state === 'suspended') await ctx.resume();
    const source = ctx.createMediaStreamSource(stream);
    const mute = ctx.createGain();
    mute.gain.value = 0;
    muteGainRef.current = mute;
    mute.connect(ctx.destination);

    const chunkSamples = 1600; // 100 ms at 16 kHz per WebSocket frame
    const pushChunk = (block: Float32Array) => {
      if (ws.readyState !== WebSocket.OPEN) return;
      let merged: Float32Array;
      if (pendingInputRef.current.length === 0) {
        merged = new Float32Array(block);
      } else {
        merged = new Float32Array(pendingInputRef.current.length + block.length);
        merged.set(pendingInputRef.current, 0);
        merged.set(block, pendingInputRef.current.length);
      }
      let offset = 0;
      while (merged.length - offset >= chunkSamples) {
        const chunk = merged.slice(offset, offset + chunkSamples);
        offset += chunkSamples;
        ws.send(chunk.buffer);
        // Input level.
        let s = 0;
        for (let i = 0; i < chunk.length; i++) s += chunk[i] * chunk[i];
        const rms = Math.sqrt(s / chunk.length);
        const now = performance.now();
        if (now - levelTickRef.current > 70) {
          levelTickRef.current = now;
          setInputLevel((p) => p * 0.55 + Math.min(1, rms * 5) * 0.45);
          setOutputLevel(Math.min(1, outLevelRef.current * 4));
          outLevelRef.current *= 0.8;
        }
      }
      pendingInputRef.current = merged.slice(offset);
    };

    let usedWorklet = false;
    try {
      if (ctx.audioWorklet) {
        const blob = new Blob([WORKLET_CODE], { type: 'application/javascript' });
        const url = URL.createObjectURL(blob);
        try {
          await ctx.audioWorklet.addModule(url);
        } finally {
          URL.revokeObjectURL(url);
        }
        const node = new AudioWorkletNode(ctx, 'rvc-capture-processor', { numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1 });
        node.port.onmessage = (ev) => {
          const data = ev.data as Float32Array;
          if (data && data.length) pushChunk(new Float32Array(data));
        };
        source.connect(node);
        node.connect(mute);
        workletRef.current = node;
        usedWorklet = true;
      }
    } catch {
      usedWorklet = false;
    }
    if (!usedWorklet) {
      const proc = ctx.createScriptProcessor(2048, 1, 1);
      proc.onaudioprocess = (ev) => {
        const data = ev.inputBuffer.getChannelData(0);
        pushChunk(new Float32Array(data));
      };
      source.connect(proc);
      proc.connect(mute);
      processorRef.current = proc;
    }

    // If the actual context rate is not 16 kHz (rare), resample manually before sending.
    const actualRate = ctx.sampleRate;
    if (Math.abs(actualRate - 16000) > 10) {
      addEvent(`Contexte micro à ${actualRate} Hz (attendu 16000 Hz) — le serveur peut dériver.`);
    }
  };

  const handleServerJson = async (msg: any, ws: WebSocket) => {
    if (msg.type === 'hello') {
      addEvent('Connecté au serveur temps réel');
    } else if (msg.type === 'ready') {
      phaseRef.current = 'live';
      setPhase('live');
      setOutSr(msg.out_sr || 48000);
      outSrRef.current = msg.out_sr || 48000;
      setModelInfo(msg.model);
      setStatusText('Micro actif — parlez !');
      addEvent(`Session prête · sortie ${msg.out_sr} Hz · blocs ${msg.block_ms} ms · modèle ${msg.model?.version} ${msg.model?.sr} Hz`);
      try {
        await ensurePlayback();
        await startCapture(ws);
      } catch (err: any) {
        const m = err?.name === 'NotAllowedError' ? 'Accès au microphone refusé. Autorisez le micro puis réessayez.' : `Micro indisponible : ${err?.message || err}`;
        setErrorText(m);
        setPhase('error');
        phaseRef.current = 'error';
        setStatusText('Micro inaccessible');
        toast.error(m);
        addEvent(`Erreur micro : ${m}`);
        ws.send(JSON.stringify({ type: 'stop' }));
      }
    } else if (msg.type === 'stats') {
      setStats(msg);
    } else if (msg.type === 'config') {
      if (msg.out_sr) {
        setOutSr(msg.out_sr);
        outSrRef.current = msg.out_sr;
      }
      addEvent('Configuration mise à jour');
    } else if (msg.type === 'error') {
      setErrorText(msg.message || 'Erreur temps réel');
      addEvent(`Serveur : ${msg.message}`);
      if (msg.message && /modèle|session|démarr/i.test(msg.message)) {
        toast.error(msg.message);
      }
    } else if (msg.type === 'stopped') {
      addEvent('Session arrêtée');
    } else if (msg.type === 'reset') {
      addEvent('Tampons réinitialisés');
      nextPlayTimeRef.current = 0;
    }
  };

  const start = async () => {
    if (!modelId) {
      toast.info('Sélectionnez un modèle');
      return;
    }
    setErrorText('');
    setStats(null);
    setPhase('connecting');
    phaseRef.current = 'connecting';
    setStatusText('Connexion au moteur…');
    cleanupAll();
    phaseRef.current = 'connecting';
    setPhase('connecting');
    try {
      await ensurePlayback();
      const ws = new WebSocket(wsUrl('/ws/realtime'));
      ws.binaryType = 'arraybuffer';
      wsRef.current = ws;
      ws.onopen = () => {
        addEvent('WebSocket ouvert · envoi de la configuration');
        ws.send(
          JSON.stringify({
            type: 'start',
            config: {
              model_id: modelIdRef.current,
              index_path: indexFileRef.current || null,
              ...paramsRef.current,
            },
          }),
        );
        setStatusText('Chargement du modèle et du micro…');
      };
      ws.onmessage = async (ev) => {
        if (typeof ev.data === 'string') {
          try {
            const msg = JSON.parse(ev.data);
            await handleServerJson(msg, ws);
          } catch {
            // ignore malformed
          }
        } else if (ev.data instanceof ArrayBuffer) {
          enqueueAudio(new Float32Array(ev.data));
        } else if (ev.data instanceof Blob) {
          const buf = await ev.data.arrayBuffer();
          enqueueAudio(new Float32Array(buf));
        }
      };
      ws.onerror = () => {
        if (phaseRef.current !== 'idle') {
          setErrorText('Connexion WebSocket impossible. Vérifiez que le backend est démarré.');
          setPhase('error');
          phaseRef.current = 'error';
          setStatusText('Connexion impossible');
          addEvent('Erreur WebSocket');
        }
      };
      ws.onclose = () => {
        if (phaseRef.current !== 'idle' && phaseRef.current !== 'error') {
          const wasLive = phaseRef.current === 'live';
          setPhase('idle');
          phaseRef.current = 'idle';
          setStatusText(wasLive ? 'Session fermée' : 'Déconnecté');
          addEvent('WebSocket fermé');
        }
        if (phaseRef.current === 'idle') {
          cleanupAudio();
        }
      };
    } catch (err) {
      const m = errorMessage(err);
      setErrorText(m);
      setPhase('error');
      phaseRef.current = 'error';
      setStatusText('Erreur');
      toast.error(m);
    }
  };

  const stop = () => {
    try {
      const ws = wsRef.current;
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: 'flush' }));
        ws.send(JSON.stringify({ type: 'stop' }));
      }
    } catch {}
    cleanupAudio();
    try {
      wsRef.current?.close();
    } catch {}
    wsRef.current = null;
    phaseRef.current = 'idle';
    setPhase('idle');
    setStatusText('Arrêté');
    setStats(null);
    addEvent('Session arrêtée par l’utilisateur');
  };

  const resetBuffers = () => {
    try {
      wsRef.current?.send(JSON.stringify({ type: 'reset' }));
      nextPlayTimeRef.current = 0;
    } catch {}
  };

  const requestStats = () => {
    try {
      wsRef.current?.send(JSON.stringify({ type: 'stats' }));
    } catch {}
  };

  useEffect(() => {
    if (phase !== 'live') return;
    const t = window.setInterval(requestStats, 2000);
    return () => window.clearInterval(t);
  }, [phase]);

  useEffect(() => {
    if (monitorGainRef.current && playbackCtxRef.current) {
      monitorGainRef.current.gain.setTargetAtTime(monitoring ? 1 : 0, playbackCtxRef.current.currentTime, 0.02);
    }
  }, [monitoring]);

  if (loading) {
    return (
      <div className="page-stack">
        <Card><div className="muted">Chargement…</div></Card>
      </div>
    );
  }

  if (models.length === 0) {
    return (
      <EmptyState
        icon={<Radio size={26} />}
        title="Aucun modèle pour le temps réel"
        description="Installez un modèle RVC (.pth ou .onnx) et les ressources HuBERT/RMVPE pour convertir votre micro en direct."
        action={
          <div className="row-wrap">
            <Link className="btn btn-primary btn-md" to="/models">Ouvrir les modèles</Link>
            <Link className="btn btn-secondary btn-md" to="/resources">Installer les ressources</Link>
          </div>
        }
      />
    );
  }

  const isLive = phase === 'live';
  const busy = phase === 'connecting' || isLive;
  const rtf = stats?.realtime_factor;
  const rtfTone = rtf === undefined || rtf === null ? 'neutral' : rtf <= 1 ? 'success' : rtf <= 2 ? 'warn' : 'danger';

  return (
    <div className="page-stack">
      <div className="rt-layout">
        <Card title="Session micro" icon={<Mic size={17} />} subtitle="La voix captée est envoyée au moteur Python puis réinjectée en audio converti">
          <div className="rt-stage">
            <div className={cls('mic-orb', isLive && 'is-live', phase === 'error' && 'is-error')}>
              {isLive ? <Mic size={44} /> : phase === 'error' ? <TriangleAlert size={40} /> : <MicOff size={40} />}
            </div>
            <div className="rt-status">
              <strong>{isLive ? 'En direct' : phase === 'connecting' ? 'Connexion…' : phase === 'error' ? 'Erreur' : 'Micro à l’arrêt'}</strong>
              <span>{errorText || statusText}</span>
            </div>
            {isLive && (
              <div className="level-meter" title="Niveau du micro">
                <div style={{ width: `${Math.round(Math.min(1, inputLevel) * 100)}%` }} />
              </div>
            )}
            <div className="row-wrap" style={{ justifyContent: 'center' }}>
              {!isLive ? (
                <Button variant="primary" size="lg" icon={<Play size={17} />} loading={phase === 'connecting'} onClick={start}>
                  {phase === 'connecting' ? 'Connexion…' : phase === 'error' ? 'Réessayer' : 'Démarrer le temps réel'}
                </Button>
              ) : (
                <Button variant="danger" size="lg" icon={<CircleStop size={17} />} onClick={stop}>
                  Arrêter
                </Button>
              )}
              <Button variant="secondary" icon={<RefreshCw size={15} />} disabled={!isLive} onClick={resetBuffers}>
                Réinitialiser les tampons
              </Button>
            </div>
            {isLive && (
              <div className="row-wrap" style={{ justifyContent: 'center' }}>
                <Toggle checked={monitoring} onChange={setMonitoring} label="Écouter la voix convertie" />
              </div>
            )}
            <div className="rt-stats">
              <div className="rt-stat">
                <strong>{outSr ? `${outSr / 1000} kHz` : '—'}</strong>
                <span>Sortie</span>
              </div>
              <div className="rt-stat">
                <strong>{params.block_ms} ms</strong>
                <span>Bloc de traitement</span>
              </div>
              <div className="rt-stat">
                <strong>{stats?.avg_block_ms !== undefined ? `${stats.avg_block_ms} ms` : '—'}</strong>
                <span>Traitement moyen</span>
              </div>
              <div className="rt-stat">
                <strong>{stats?.input_seconds !== undefined ? `${stats.input_seconds} s` : '—'}</strong>
                <span>Audio traité</span>
              </div>
              <div className="rt-stat">
                <strong>
                  {rtf !== undefined && rtf !== null ? (
                    <Badge tone={rtfTone as any}>{rtf}×</Badge>
                  ) : (
                    '—'
                  )}
                </strong>
                <span>Facteur temps réel</span>
              </div>
              <div className="rt-stat">
                <strong>{params.f0_method.toUpperCase()}</strong>
                <span>Méthode F0</span>
              </div>
            </div>
            {isLive && rtf !== undefined && rtf !== null && rtf > 1 && (
              <Notice tone="warn">
                <strong>Latence élevée :</strong> le traitement prend {rtf}× la durée réelle (surtout sur CPU). La voix arrivera avec du retard ; réduisez la qualité F0 (PM) ou utilisez un GPU NVIDIA pour du vrai temps réel.
              </Notice>
            )}
            <Notice tone="info">
              <Headphones size={16} style={{ flex: '0 0 auto', marginTop: 1 }} />
              <span>Utilisez un casque pour éviter le larsen (le micro peut réentendre les haut-parleurs). L’annulation d’écho est désactivée pour préserver le timbre.</span>
            </Notice>
          </div>
        </Card>

        <div className="stack">
          <Card title="Voix & paramètres temps réel" icon={<SlidersHorizontal size={17} />} subtitle="Les réglages de voix s’appliquent immédiatement pendant une session">
            <div className="stack">
              <Field label="Modèle RVC" hint={isLive ? 'Arrêtez la session pour changer de modèle' : undefined}>
                <select className="select" value={modelId} onChange={(e) => setModelId(e.target.value)} disabled={busy}>
                  {models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.display_name} — {m.version?.toUpperCase()} {m.sr ? `${m.sr / 1000}k` : ''} {m.kind.toUpperCase()}
                    </option>
                  ))}
                </select>
              </Field>
              {modelInfo && isLive && (
                <div className="row-wrap">
                  <Badge tone="success" dot>Chargé</Badge>
                  <Badge tone="info">{modelInfo.version?.toUpperCase()} · {modelInfo.sr} Hz</Badge>
                  <Badge tone="neutral">{modelInfo.f0 ? 'F0 actif' : 'sans F0'}</Badge>
                </div>
              )}
              <div className="params-grid">
                <Field label="Index FAISS">
                  <select className="select" value={indexFile} onChange={(e) => setIndexFile(e.target.value)} disabled={busy}>
                    <option value="">Aucun index</option>
                    {indices.map((ix) => (
                      <option key={ix.filename} value={ix.filename}>{ix.filename}</option>
                    ))}
                  </select>
                </Field>
                <Field label="Transposition (demi-tons)">
                  <div className="pitch-control">
                    <Button variant="ghost" size="sm" disabled={false} onClick={() => setP('pitch', Math.max(-48, params.pitch - 1))}>−</Button>
                    <input className="input" type="number" min={-48} max={48} value={params.pitch} onChange={(e) => setP('pitch', Math.max(-48, Math.min(48, parseInt(e.target.value || '0'))))} />
                    <Button variant="ghost" size="sm" disabled={false} onClick={() => setP('pitch', Math.min(48, params.pitch + 1))}>+</Button>
                    <Button variant="ghost" size="sm" onClick={() => setP('pitch', 0)}>0</Button>
                  </div>
                </Field>
                <Field label="Méthode F0">
                  <select className="select" value={params.f0_method} onChange={(e) => setP('f0_method', e.target.value)}>
                    {Object.entries(f0Methods).filter(([, ok]) => ok).map(([k]) => (
                      <option key={k} value={k}>{k.toUpperCase()}</option>
                    ))}
                  </select>
                </Field>
                <Field label="Fréquence de sortie">
                  <select className="select" value={params.output_sr} onChange={(e) => setP('output_sr', parseInt(e.target.value))} disabled={isLive}>
                    {[16000, 24000, 32000, 44100, 48000].map((sr) => (
                      <option key={sr} value={sr}>{sr / 1000} kHz</option>
                    ))}
                  </select>
                </Field>
              </div>
              {(selectedModel?.n_spk || 1) > 1 && (
                <Field label="Locuteur cible">
                  <select className="select" value={params.speaker_id} onChange={(e) => setP('speaker_id', parseInt(e.target.value))}>
                    {(selectedModel.speakers || []).map((sp: any, i: number) => (
                      <option key={i} value={sp.id ?? i}>{sp.name || `Locuteur ${i}`}</option>
                    ))}
                  </select>
                </Field>
              )}
              <Slider label="Index rate" value={params.index_rate} min={0} max={1} step={0.01} disabled={!indexFile} onChange={(v) => setP('index_rate', v)} format={(v) => v.toFixed(2)} />
              <Slider label="RMS mix rate" value={params.rms_mix_rate} min={0} max={1} step={0.01} onChange={(v) => setP('rms_mix_rate', v)} format={(v) => v.toFixed(2)} />
              <Slider label="Protection" value={params.protect} min={0} max={0.5} step={0.01} onChange={(v) => setP('protect', v)} format={(v) => v.toFixed(2)} />
              <Slider label="Formant" value={params.formant} min={-12} max={12} step={0.5} onChange={(v) => setP('formant', v)} format={(v) => `${v > 0 ? '+' : ''}${v.toFixed(1)} st`} />
              <Collapse title="Latence, gains & portes" icon={<Timer size={15} />}>
                <div className="params-grid">
                  <Field label="Taille de bloc (ms)" hint="Plus grand = moins de coupures, plus de latence">
                    <select className="select" value={params.block_ms} onChange={(e) => setP('block_ms', parseInt(e.target.value))} disabled={isLive}>
                      {[240, 320, 400, 480, 560, 640, 800].map((ms) => (
                        <option key={ms} value={ms}>{ms} ms</option>
                      ))}
                    </select>
                  </Field>
                  <Field label="Contexte (ms)" hint="Audio passé ajouté avant chaque bloc pour la continuité">
                    <select className="select" value={params.context_ms} onChange={(e) => setP('context_ms', parseInt(e.target.value))} disabled={isLive}>
                      {[0, 60, 120, 200, 300].map((ms) => (
                        <option key={ms} value={ms}>{ms} ms</option>
                      ))}
                    </select>
                  </Field>
                  <Field label="Fondu enchaîné (ms)">
                    <select className="select" value={params.crossfade_ms} onChange={(e) => setP('crossfade_ms', parseInt(e.target.value))} disabled={isLive}>
                      {[0, 30, 60, 100, 150].map((ms) => (
                        <option key={ms} value={ms}>{ms} ms</option>
                      ))}
                    </select>
                  </Field>
                  <Field label="Seuil de silence" hint="Sous ce niveau, le bloc n’est pas converti (économie CPU)">
                    <input className="input" type="number" step={0.001} min={0} max={0.2} value={params.silent_threshold} onChange={(e) => setP('silent_threshold', Math.max(0, Math.min(0.2, parseFloat(e.target.value || '0'))))} />
                  </Field>
                </div>
                <Slider label="Gain d’entrée" value={params.input_gain} min={0.2} max={3} step={0.05} onChange={(v) => setP('input_gain', v)} format={(v) => `${(20 * Math.log10(v)).toFixed(0)} dB`} />
                <Slider label="Gain de sortie" value={params.output_gain} min={0.2} max={3} step={0.05} onChange={(v) => setP('output_gain', v)} format={(v) => `${(20 * Math.log10(v)).toFixed(0)} dB`} />
              </Collapse>
            </div>
          </Card>

          <Card
            title="Journal de session"
            icon={<Waves size={17} />}
            actions={
              <Button variant="ghost" size="sm" onClick={() => setShowLogs((v) => !v)}>
                {showLogs ? 'Masquer' : `Afficher (${events.length})`}
              </Button>
            }
          >
            {showLogs ? (
              <div className="log-view" style={{ maxHeight: 170 }}>
                {events.length === 0 ? <span className="muted">Aucun événement.</span> : events.map((e, i) => <div key={i}>{e}</div>)}
              </div>
            ) : (
              <div className="muted small">Les événements de connexion, de chargement et les statistiques sont enregistrés ici.</div>
            )}
          </Card>
        </div>
      </div>
    </div>
  );
}
