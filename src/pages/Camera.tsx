import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera as CameraIcon,
  CircleStop,
  Download,
  ImagePlus,
  Info,
  Play,
  RefreshCw,
  ScanFace,
  Sparkles,
  Trash2,
  Upload,
  Video,
  VideoOff,
  Wand2,
  X,
  Zap,
} from 'lucide-react';
import { apiDelete, apiGet, apiPost, apiPostForm, cancelJob, errorMessage, isJobActive, Job, watchJob, wsUrl } from '../api';
import {
  Badge,
  Button,
  Card,
  EmptyState,
  Field,
  IconButton,
  LogView,
  Notice,
  ProgressBar,
  Slider,
  Spinner,
  cls,
  formatBytes,
  formatTimeAgo,
  useToast,
} from '../components/ui';

export default function Camera() {
  const toast = useToast();
  const [status, setStatus] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [targets, setTargets] = useState<any[]>([]);
  const [activeTarget, setActiveTarget] = useState<string>('');
  const [uploading, setUploading] = useState(false);
  const [photoName, setPhotoName] = useState('');
  const [job, setJob] = useState<Job | null>(null);
  const [starting, setStarting] = useState(false);

  const [live, setLive] = useState(false);
  const [showOriginal, setShowOriginal] = useState(false);
  const [mirror, setMirror] = useState(true);
  const [fpsLimit, setFpsLimit] = useState(15);
  const [fps, setFps] = useState(0);
  const [latency, setLatency] = useState(0);
  const [camError, setCamError] = useState('');

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const captureRef = useRef<HTMLCanvasElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const abortRef = useRef<{ aborted: boolean } | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);
  const runningRef = useRef(false);
  const awaitingRef = useRef(false);
  const lastSendRef = useRef(0);
  const sentAtRef = useRef(0);
  const framesRef = useRef<number[]>([]);
  const activeTargetRef = useRef('');
  const mirrorRef = useRef(true);
  const fpsRef = useRef(15);

  activeTargetRef.current = activeTarget;
  mirrorRef.current = mirror;
  fpsRef.current = fpsLimit;

  const load = useCallback(async (silent = false) => {
    try {
      const res = await apiGet('/api/camera/status');
      setStatus(res);
      const list = res.targets || [];
      setTargets(list);
      setActiveTarget((prev) => (prev && list.some((t: any) => t.id === prev) ? prev : list[0]?.id || ''));
    } catch (err) {
      if (!silent) toast.error(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }, [toast]);

  useEffect(() => {
    load();
    return () => {
      stopLive(true);
      if (abortRef.current) abortRef.current.aborted = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const active = isJobActive(job);
  const track = async (res: any, doneMsg: string) => {
    if (!res?.job) return;
    setJob(res.job);
    const controller = { aborted: false };
    abortRef.current = controller;
    try {
      const final = await watchJob(res.job.id, (j) => setJob(j), { interval: 900, logs: 300, signal: controller });
      if (controller.aborted) return;
      setJob(final);
      if (final.status === 'completed') toast.success(doneMsg);
      else if (final.status === 'failed') toast.error(final.error || 'La tâche a échoué');
      await load(true);
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const installDeps = async () => {
    try {
      const res = await apiPost('/api/deps/install', { features: ['camera'] });
      await track(res, 'Dépendances Caméra installées');
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const installModels = async () => {
    try {
      const res = await apiPost('/api/camera/install', {});
      await track(res, 'Modèles Caméra installés');
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const cancelActive = async () => {
    if (!job) return;
    try {
      await cancelJob(job.id);
      toast.info('Annulation demandée');
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const uploadPhoto = async (file: File) => {
    if (!file) return;
    if (!/^image\//.test(file.type)) {
      toast.error('Choisissez une image (JPG, PNG, WEBP)');
      return;
    }
    setUploading(true);
    try {
      const form = new FormData();
      form.append('file', file);
      form.append('name', photoName.trim() || file.name.replace(/\.[^.]+$/, '').slice(0, 32) || 'Visage');
      const res = await apiPostForm('/api/camera/targets', form);
      toast.success(`Photo source ajoutée (${res.target.face_count} visage(s) détecté(s))`);
      setPhotoName('');
      await load(true);
      setActiveTarget(res.target.id);
      if (live) {
        // Switch the live session to the new identity.
        if (wsRef.current?.readyState === WebSocket.OPEN) wsRef.current.send(JSON.stringify({ type: 'start', target_id: res.target.id }));
      }
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setUploading(false);
      if (fileRef.current) fileRef.current.value = '';
    }
  };

  const removeTarget = async (id: string) => {
    try {
      await apiDelete(`/api/camera/targets/${id}`);
      toast.success('Photo supprimée');
      if (live && activeTargetRef.current === id) stopLive();
      await load(true);
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const drawFrameTo = (target: HTMLCanvasElement | null, source: HTMLVideoElement, w: number, h: number) => {
    if (!target) return;
    if (target.width !== w || target.height !== h) {
      target.width = w;
      target.height = h;
    }
    const ctx = target.getContext('2d');
    if (!ctx) return;
    if (mirrorRef.current) {
      ctx.save();
      ctx.translate(w, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(source, 0, 0, w, h);
      ctx.restore();
    } else {
      ctx.drawImage(source, 0, 0, w, h);
    }
  };

  const frameLoop = useCallback(() => {
    if (!runningRef.current) return;
    const video = videoRef.current;
    const ws = wsRef.current;
    const now = performance.now();
    const interval = 1000 / Math.max(1, fpsRef.current);
    if (video && ws && ws.readyState === WebSocket.OPEN && video.readyState >= 2 && !awaitingRef.current && now - lastSendRef.current >= interval) {
      const vw = video.videoWidth || 640;
      const vh = video.videoHeight || 480;
      const scale = Math.min(1, 640 / vw);
      const w = Math.max(160, Math.round((vw * scale) / 2) * 2);
      const h = Math.max(120, Math.round((vh * scale) / 2) * 2);
      const cap = captureRef.current || (captureRef.current = document.createElement('canvas'));
      drawFrameTo(cap, video, w, h);
      cap.toBlob(
        (blob) => {
          if (!blob || !ws || ws.readyState !== WebSocket.OPEN || awaitingRef.current) return;
          awaitingRef.current = true;
          sentAtRef.current = performance.now();
          lastSendRef.current = performance.now();
          ws.send(blob);
        },
        'image/jpeg',
        0.82,
      );
    }
    requestAnimationFrame(frameLoop);
  }, []);

  const stopLive = (silent = false) => {
    runningRef.current = false;
    awaitingRef.current = false;
    try {
      if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) wsRef.current.send(JSON.stringify({ type: 'stop' }));
      wsRef.current?.close();
    } catch {
      // ignore
    }
    wsRef.current = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    const ctx = canvasRef.current?.getContext('2d');
    if (ctx && canvasRef.current) ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
    setLive(false);
    setFps(0);
    setLatency(0);
    if (!silent) toast.info('Caméra arrêtée');
  };

  const startLive = async () => {
    if (!status?.ready) {
      toast.info(status?.deps_ok ? 'Installez d’abord les modèles Caméra' : 'Installez d’abord les dépendances Caméra');
      return;
    }
    if (!activeTargetRef.current) {
      toast.info('Ajoutez une photo source (un visage de face)');
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setCamError('La caméra n’est pas accessible dans cet environnement (WebView sans autorisation ou page non sécurisée).');
      return;
    }
    setStarting(true);
    setCamError('');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
        audio: false,
      });
      streamRef.current = stream;
      const video = videoRef.current;
      if (!video) throw new Error('Élément vidéo indisponible');
      video.srcObject = stream;
      await video.play().catch(() => undefined);

      const ws = new WebSocket(wsUrl('/ws/camera'));
      wsRef.current = ws;
      ws.binaryType = 'arraybuffer';
      ws.onopen = () => {
        ws.send(JSON.stringify({ type: 'start', target_id: activeTargetRef.current }));
      };
      ws.onmessage = async (ev) => {
        if (typeof ev.data === 'string') {
          try {
            const msg = JSON.parse(ev.data);
            if (msg.type === 'ready') {
              runningRef.current = true;
              setLive(true);
              awaitingRef.current = false;
              framesRef.current = [];
              requestAnimationFrame(frameLoop);
            } else if (msg.type === 'error') {
              toast.error(msg.message || 'Erreur caméra');
              if (!runningRef.current) stopLive(true);
            }
          } catch {
            // ignore malformed message
          }
          return;
        }
        const now = performance.now();
        if (sentAtRef.current) setLatency(Math.round(now - sentAtRef.current));
        framesRef.current.push(now);
        while (framesRef.current.length && now - framesRef.current[0] > 2000) framesRef.current.shift();
        setFps(Math.round((framesRef.current.length / 2) * 10) / 10);
        awaitingRef.current = false;
        try {
          const bitmap = await createImageBitmap(new Blob([ev.data], { type: 'image/jpeg' }));
          const canvas = canvasRef.current;
          if (canvas) {
            if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
              canvas.width = bitmap.width;
              canvas.height = bitmap.height;
            }
            canvas.getContext('2d')?.drawImage(bitmap, 0, 0);
          }
          bitmap.close();
        } catch {
          // ignore frame decode errors
        }
      };
      ws.onerror = () => {
        setCamError('Connexion au moteur Caméra impossible.');
        stopLive(true);
      };
      ws.onclose = () => {
        if (runningRef.current) {
          runningRef.current = false;
          setLive(false);
        }
      };
    } catch (err: any) {
      const msg = err?.name === 'NotAllowedError'
        ? 'Accès à la caméra refusé. Autorisez la caméra dans les paramètres de l’application (ou de Windows).'
        : err?.name === 'NotFoundError'
          ? 'Aucune caméra détectée sur cet ordinateur.'
          : `Caméra indisponible : ${err?.message || err}`;
      setCamError(msg);
      streamRef.current?.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    } finally {
      setStarting(false);
    }
  };

  if (loading) {
    return (
      <div className="page-stack">
        <Card><Spinner label="Vérification de la Caméra Studio…" /></Card>
      </div>
    );
  }

  const depsOk = !!status?.deps_ok;
  const modelsOk = !!status?.models_ready;
  const ready = depsOk && modelsOk;
  const models: any[] = status?.models || [];
  const missingModels = models.filter((m) => !m.installed);
  const activeTargetObj = targets.find((t) => t.id === activeTarget);

  return (
    <div className="page-stack">
      {!ready && (
        <Card title="Installation automatique de la Caméra Studio" icon={<Download size={17} />} subtitle="Les dépendances et modèles ne sont téléchargés que lorsque vous utilisez cette fonctionnalité.">
          <div className="stack">
            <div className="dep-grid">
              {models.map((m) => (
                <div className={cls('dep-card', !m.installed && 'is-missing')} key={m.filename}>
                  <div className="card-icon" style={{ width: 36, height: 36, display: 'grid', placeItems: 'center' }}>
                    <ScanFace size={17} />
                  </div>
                  <div className="main-col" style={{ flex: 1 }}>
                    <strong>{m.label}</strong>
                    <span className="muted small">{m.installed ? `Installé · ${formatBytes(m.size_bytes)}` : m.expected_size ? `À télécharger · ${formatBytes(m.expected_size)}` : 'À télécharger'}</span>
                  </div>
                  <Badge tone={m.installed ? 'success' : 'warn'}>{m.installed ? 'Prêt' : 'Manquant'}</Badge>
                </div>
              ))}
            </div>
            {!depsOk && (
              <Notice tone="warn">Dépendances Python manquantes : {status?.missing_deps?.join(', ')}. Cliquez sur « Installer les dépendances ».</Notice>
            )}
            {depsOk && missingModels.length > 0 && (
              <Notice tone="info">Les modèles ONNX (InSwapper, SCRFD, ArcFace — environ 840 Mo) sont téléchargés depuis Hugging Face et GitHub. Ils sont installés en local dans assets/camera et ne quittent jamais votre machine.</Notice>
            )}
            <div className="row-wrap">
              {!depsOk && (
                <Button variant="secondary" icon={<Download size={15} />} loading={active && job?.type === 'deps'} disabled={active} onClick={installDeps}>
                  Installer les dépendances Caméra
                </Button>
              )}
              {depsOk && missingModels.length > 0 && (
                <Button variant="primary" icon={<Download size={16} />} loading={active && job?.type === 'camera'} disabled={active} onClick={installModels}>
                  Installer les modèles Caméra (840 Mo)
                </Button>
              )}
              <Button variant="ghost" icon={<RefreshCw size={15} />} disabled={active} onClick={() => load(true)}>Actualiser</Button>
            </div>
            {job && (
              <div className="job-item">
                <div className="job-item-head">
                  <span className="job-item-title">{job.title}</span>
                  <div className="row" style={{ gap: 6 }}>
                    <Badge tone={job.status === 'completed' ? 'success' : job.status === 'failed' ? 'danger' : 'info'} dot={active}>{job.status === 'running' ? 'En cours' : job.status === 'completed' ? 'Terminé' : job.status === 'failed' ? 'Échec' : job.status}</Badge>
                    {active && <Button variant="danger" size="sm" icon={<CircleStop size={14} />} onClick={cancelActive}>Annuler</Button>}
                  </div>
                </div>
                <ProgressBar value={job.progress} label={<><span>{job.message}</span><span>{Math.round(job.progress * 100)} %</span></>} tone={job.status === 'failed' ? 'danger' : 'accent'} />
                {job.error && <Notice tone="danger">{job.error}</Notice>}
                {job.logs && job.logs.length > 0 && <LogView lines={job.logs.slice(-80)} maxHeight={160} />}
              </div>
            )}
          </div>
        </Card>
      )}

      <div className="convert-layout">
        <Card
          title="Caméra en direct"
          icon={<CameraIcon size={17} />}
          subtitle="Face swap temps réel : votre visage est remplacé par celui de la photo source, image par image, directement sur votre machine."
          actions={
            live ? (
              <Button variant="danger" icon={<VideoOff size={15} />} onClick={() => stopLive()}>Arrêter</Button>
            ) : (
              <Button variant="primary" icon={<Video size={15} />} loading={starting} disabled={!ready || active || !activeTarget} onClick={startLive}>
                Démarrer la caméra
              </Button>
            )
          }
        >
          <div className="stack">
            <div className="camera-stage">
              <div className={cls('camera-live-dot', !live && 'is-off')}>{live ? 'LIVE' : 'HORS LIGNE'}</div>
              <div className="camera-video-wrap">
                <video ref={videoRef} playsInline muted style={{ display: live && showOriginal ? 'block' : 'none', transform: mirror ? 'scaleX(-1)' : undefined }} />
                <canvas ref={canvasRef} style={{ display: live && !showOriginal ? 'block' : 'none', transform: showOriginal && mirror ? 'scaleX(-1)' : undefined }} />
                {!live && (
                  <div style={{ padding: 26, textAlign: 'center', maxWidth: 430 }} className="stack">
                    <div style={{ display: 'grid', placeItems: 'center' }}>
                      <div className="card-icon" style={{ width: 66, height: 66, display: 'grid', placeItems: 'center' }}>
                        <ScanFace size={30} />
                      </div>
                    </div>
                    <div>
                      <h3 style={{ fontSize: 17 }}>{ready ? (activeTarget ? 'Caméra prête' : 'Choisissez une photo source') : 'Installez les composants Caméra'}</h3>
                      <p className="muted small" style={{ marginTop: 6 }}>
                        {ready
                          ? activeTarget
                            ? 'Cliquez sur « Démarrer la caméra ». Le premier plan peut prendre quelques secondes (chargement des modèles).'
                            : 'Ajoutez une photo nette de face (un seul visage) dans le panneau « Photo source », puis démarrez la caméra.'
                          : 'Téléchargez les modèles ONNX une seule fois, puis profitez du face swap en direct.'}
                      </p>
                    </div>
                    {ready && activeTarget && (
                      <div style={{ display: 'flex', justifyContent: 'center' }}>
                        <Button variant="primary" size="lg" icon={<Play size={17} />} loading={starting} onClick={startLive}>Démarrer la caméra</Button>
                      </div>
                    )}
                  </div>
                )}
              </div>
              {live && (
                <div className="row-wrap" style={{ position: 'absolute', bottom: 10, left: 10, zIndex: 3 }}>
                  <Badge tone="success" dot>IA locale</Badge>
                  <Badge tone="info">{fps.toFixed(1)} i/s</Badge>
                  <Badge tone="neutral">~{latency} ms</Badge>
                  {activeTargetObj && <Badge tone="violet">{activeTargetObj.name}</Badge>}
                </div>
              )}
            </div>

            {camError && <Notice tone="danger">{camError}</Notice>}

            <div className="row-wrap" style={{ justifyContent: 'space-between' }}>
              <div className="row-wrap">
                <Button variant={showOriginal ? 'soft' : 'primary'} size="sm" icon={<Video size={14} />} disabled={!live} onClick={() => setShowOriginal(false)}>Visage échangé</Button>
                <Button variant={showOriginal ? 'primary' : 'soft'} size="sm" icon={<CameraIcon size={14} />} disabled={!live} onClick={() => setShowOriginal(true)}>Caméra brute</Button>
                <Button variant={mirror ? 'secondary' : 'ghost'} size="sm" icon={<RefreshCw size={14} />} onClick={() => setMirror((v) => !v)}>Miroir {mirror ? 'activé' : 'désactivé'}</Button>
              </div>
              <div style={{ minWidth: 190 }}>
                <Slider label={`Images par seconde : ${fpsLimit}`} value={fpsLimit} min={5} max={30} step={1} onChange={setFpsLimit} format={(v) => `${v} i/s`} />
              </div>
            </div>

            <Notice tone="info">
              <strong>Performance :</strong> le face swap ONNX tourne sur CPU (environ 3 à 4 s par image, soit ~0,3 i/s) et devient fluide (15 à 30 i/s) avec un GPU CUDA. Le traitement est local : aucune image n’est envoyée sur Internet. La caméra nécessite l’autorisation du système ; en cas de refus, vérifiez les paramètres de confidentialité Windows (Caméra) ou du navigateur.
            </Notice>
          </div>
        </Card>

        <div className="stack">
          <Card title="Photo source" icon={<ImagePlus size={17} />} subtitle="Un seul visage de face, photo nette et bien éclairée (JPG, PNG, WEBP)">
            <div className="stack">
              <Field label="Nom de la photo (optionnel)">
                <input className="input" placeholder="Ex. Acteur, Avatar, Moi…" value={photoName} onChange={(e) => setPhotoName(e.target.value)} disabled={uploading || !ready} />
              </Field>
              <input ref={fileRef} type="file" accept="image/png,image/jpeg,image/webp" style={{ display: 'none' }} onChange={(e) => e.target.files?.[0] && uploadPhoto(e.target.files[0])} />
              <Button variant="primary" icon={<Upload size={15} />} loading={uploading} disabled={!ready || uploading} onClick={() => fileRef.current?.click()} className="is-block">
                Ajouter une photo source
              </Button>
              {!ready && <div className="muted small">Installez d’abord les composants Caméra ci-dessus.</div>}
              {targets.length === 0 ? (
                <div className="muted small" style={{ padding: '14px 0', textAlign: 'center' }}>Aucune photo pour l’instant. Ajoutez une photo pour découvrir les visages détectés.</div>
              ) : (
                <div className="camera-targets">
                  {targets.map((t) => (
                    <div key={t.id} className={cls('camera-target', t.id === activeTarget && 'is-active')} title={`${t.name} · ${t.face_count} visage(s)`} onClick={() => { setActiveTarget(t.id); if (live && wsRef.current?.readyState === WebSocket.OPEN) wsRef.current.send(JSON.stringify({ type: 'start', target_id: t.id })); }}>
                      <img src={t.thumb_url} alt={t.name} />
                      <span className="del" onClick={(e) => { e.stopPropagation(); removeTarget(t.id); }}><X size={12} /></span>
                    </div>
                  ))}
                </div>
              )}
              {activeTargetObj && (
                <div className="kv-list">
                  <div className="kv-row"><span>Photo active</span><strong>{activeTargetObj.name}</strong></div>
                  <div className="kv-row"><span>Visages détectés</span><strong>{activeTargetObj.face_count}</strong></div>
                  <div className="kv-row"><span>Ajoutée</span><strong>{formatTimeAgo(activeTargetObj.created_at)}</strong></div>
                </div>
              )}
              <Notice tone="warn">
                Le visage le plus grand de la photo est utilisé comme identité source. Utilisez cette fonction de manière responsable : n’usurpez pas l’identité d’autrui sans consentement.
              </Notice>
            </div>
          </Card>

          <Card title="Pipeline IA embarqué" icon={<Sparkles size={17} />}>
            <div className="song-flow">
              {[
                { icon: <ScanFace size={15} />, title: 'SCRFD 10G', sub: 'Détecte les visages et 5 points clés dans chaque image (640 px).' },
                { icon: <Zap size={15} />, title: 'ArcFace R50', sub: 'Calcule l’empreinte d’identité 512D de votre photo source.' },
                { icon: <Wand2 size={15} />, title: 'InSwapper 128', sub: 'Échange le visage puis le recolle avec un masque progressif.' },
              ].map((s) => (
                <div className="flow-step" key={s.title}>
                  <span className="card-icon" style={{ width: 32, height: 32, display: 'grid', placeItems: 'center', flex: '0 0 auto' }}>{s.icon}</span>
                  <div className="main-col" style={{ flex: 1 }}>
                    <strong>{s.title}</strong>
                    <span className="muted small">{s.sub}</span>
                  </div>
                </div>
              ))}
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}
