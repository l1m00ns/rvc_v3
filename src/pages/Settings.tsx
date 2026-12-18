import React, { useCallback, useEffect, useState } from 'react';
import {
  Cpu,
  Database,
  Gauge,
  HardDrive,
  Info,
  MemoryStick,
  MonitorCog,
  RefreshCw,
  RotateCcw,
  Save,
  Server,
  Settings as SettingsIcon,
  Terminal,
  Zap,
} from 'lucide-react';
import { apiGet, apiPost, errorMessage } from '../api';
import {
  Badge,
  Button,
  Card,
  Field,
  Notice,
  Spinner,
  formatBytes,
  useToast,
} from '../components/ui';

const DEFAULTS = { device: 'auto', output_format: 'wav', default_f0_method: 'rmvpe', cpu_threads: 0, hf_endpoint: 'https://huggingface.co' };

export default function Settings() {
  const toast = useToast();
  const [settings, setSettings] = useState<any>(DEFAULTS);
  const [saved, setSaved] = useState<any>(DEFAULTS);
  const [methods, setMethods] = useState<Record<string, boolean>>({});
  const [info, setInfo] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');

  const load = useCallback(async () => {
    try {
      const [s, i] = await Promise.all([apiGet('/api/settings'), apiGet('/api/system/info')]);
      setSettings({ ...DEFAULTS, ...(s.settings || {}) });
      setSaved({ ...DEFAULTS, ...(s.settings || {}) });
      setInfo(i);
      setMethods(i.f0_methods || {});
      setError('');
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const dirty = JSON.stringify(settings) !== JSON.stringify(saved);

  const save = async () => {
    setSaving(true);
    try {
      const res = await apiPost('/api/settings', {
        ...settings,
        cpu_threads: parseInt(String(settings.cpu_threads || 0)),
      });
      setSettings({ ...DEFAULTS, ...(res.settings || {}) });
      setSaved({ ...DEFAULTS, ...(res.settings || {}) });
      toast.success('Paramètres enregistrés — moteurs rechargés');
      await load();
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setSaving(false);
    }
  };

  const resetDefaults = () => {
    setSettings({ ...DEFAULTS, hf_endpoint: 'https://huggingface.co' });
  };

  if (loading) {
    return (
      <div className="page-stack">
        <Card><Spinner label="Chargement des paramètres…" /></Card>
      </div>
    );
  }

  const gpus = info?.gpus || [];

  return (
    <div className="settings-layout">
      <div className="stack">
        {error && <Notice tone="danger">Impossible de charger les paramètres : {error}</Notice>}
        <Card
          title="Paramètres généraux"
          icon={<SettingsIcon size={17} />}
          subtitle="Ces réglages s’appliquent immédiatement à tous les nouveaux traitements. Les moteurs sont rechargés à l’enregistrement."
          actions={
            <div className="row" style={{ gap: 8 }}>
              <Button variant="ghost" icon={<RotateCcw size={15} />} disabled={!dirty || saving} onClick={resetDefaults}>
                Valeurs par défaut
              </Button>
              <Button variant="primary" icon={<Save size={15} />} loading={saving} disabled={!dirty || saving} onClick={save}>
                Enregistrer
              </Button>
            </div>
          }
        >
          <div className="stack">
            <div className="form-grid">
              <Field label="Périphérique de calcul" hint="Auto choisit CUDA si disponible, sinon CPU. Le changement recharge les moteurs RVC.">
                <select className="select" value={settings.device} onChange={(e) => setSettings({ ...settings, device: e.target.value })}>
                  <option value="auto">Automatique (recommandé)</option>
                  <option value="cpu">CPU uniquement</option>
                  <option value="cuda">GPU CUDA</option>
                  <option value="cuda:0">GPU CUDA (cuda:0)</option>
                  <option value="mps">Apple Silicon (MPS)</option>
                </select>
              </Field>
              <Field label="Méthode F0 par défaut" hint="Utilisée dans la conversion et les outils quand aucune méthode n’est précisée.">
                <select className="select" value={settings.default_f0_method} onChange={(e) => setSettings({ ...settings, default_f0_method: e.target.value })}>
                  {Object.entries(methods).filter(([, ok]) => ok).map(([k]) => (
                    <option key={k} value={k}>{k === 'rmvpe' ? 'RMVPE (recommandé)' : k === 'pm' ? 'PM / PYIN (fallback)' : k.toUpperCase()}</option>
                  ))}
                </select>
              </Field>
              <Field label="Format de sortie par défaut" hint="Format des fichiers convertis (surchargeable dans la page Conversion).">
                <select className="select" value={settings.output_format} onChange={(e) => setSettings({ ...settings, output_format: e.target.value })}>
                  {['wav', 'flac', 'mp3', 'ogg', 'm4a', 'opus'].map((f) => (
                    <option key={f} value={f}>{f.toUpperCase()}{f === 'wav' ? ' (sans perte)' : ''}</option>
                  ))}
                </select>
              </Field>
              <Field label="Threads CPU" hint="0 = automatique (nombre de cœurs physiques). Limiter peut réduire la latence pendant l’écoute.">
                <input className="input" type="number" min={0} max={256} value={settings.cpu_threads} onChange={(e) => setSettings({ ...settings, cpu_threads: Math.max(0, parseInt(e.target.value || '0')) })} />
              </Field>
            </div>
            <Field label="Point de terminaison Hugging Face" hint="Utilisez un miroir (ex. https://hf-mirror.com) si huggingface.co est inaccessible depuis votre réseau.">
              <input className="input mono" value={settings.hf_endpoint} onChange={(e) => setSettings({ ...settings, hf_endpoint: e.target.value })} placeholder="https://huggingface.co" />
            </Field>
            <Notice tone="info">
              Le changement de périphérique, de threads ou de miroir Hugging Face vide les caches de moteurs (RMVPE, HuBERT, index) pour qu’ils soient rechargés avec les nouveaux réglages.
            </Notice>
          </div>
        </Card>

        <Card title="Informations système" icon={<MonitorCog size={17} />} subtitle="État réel du moteur Python et du matériel détecté">
          <div className="kv-list">
            <div className="kv-row"><span><Server size={13} style={{ verticalAlign: -2, marginRight: 6 }} />Version RVC Studio</span><strong>{info?.version || '—'}</strong></div>
            <div className="kv-row"><span>PyTorch</span><strong>{info?.torch || '—'}</strong></div>
            <div className="kv-row"><span>Périphérique actif</span><strong><Badge tone="info">{info?.device === 'cpu' ? 'CPU' : 'GPU'} · {info?.dtype}</Badge></strong></div>
            <div className="kv-row"><span>CUDA disponible</span><strong>{info?.cuda_available ? <Badge tone="success">Oui</Badge> : <Badge tone="neutral">Non</Badge>}</strong></div>
            <div className="kv-row"><span>Précision mixte (half)</span><strong>{info?.is_half ? 'Oui' : 'Non'}</strong></div>
            <div className="kv-row"><span>Fournisseurs ONNX Runtime</span><strong>{(info?.onnx_providers || []).join(', ') || 'CPUExecutionProvider'}</strong></div>
            <div className="kv-row"><span><Cpu size={13} style={{ verticalAlign: -2, marginRight: 6 }} />Processeurs</span><strong>{info?.cpu_count ?? '—'} cœur(s) logiques · {info?.cpu_threads ?? '—'} thread(s) Torch</strong></div>
            <div className="kv-row"><span><MemoryStick size={13} style={{ verticalAlign: -2, marginRight: 6 }} />Mémoire RAM</span><strong>{info?.ram_available_gb != null ? `${info.ram_available_gb} Go libres / ${info.ram_total_gb} Go` : '—'}</strong></div>
            <div className="kv-row"><span><HardDrive size={13} style={{ verticalAlign: -2, marginRight: 6 }} />Espace disque libre</span><strong>{info?.disk_free_gb != null ? `${info.disk_free_gb} Go` : '—'}</strong></div>
          </div>
          {gpus.length > 0 ? (
            <div className="stack-sm" style={{ marginTop: 12 }}>
              {gpus.map((g: any, i: number) => (
                <div className="dataset-row" key={i}>
                  <Zap size={15} style={{ color: 'var(--accent)' }} />
                  <div className="main-col">
                    <strong>{g.name || g}</strong>
                    <span>{typeof g === 'string' ? 'GPU détecté' : `${g.vram_total_gb ?? g.vram_gb ?? '—'} Go VRAM${g.compute ? ` · compute ${g.compute}` : ''}`}</span>
                  </div>
                  <Badge tone="success">CUDA</Badge>
                </div>
              ))}
            </div>
          ) : (
            <Notice tone="warn" style={{ marginTop: 12 }}>
              Aucun GPU CUDA détecté : toutes les opérations (conversion, entraînement, temps réel) s’exécutent sur le CPU. Le temps réel peut être plus lent que le temps réel ; privilégiez la conversion par lots.
            </Notice>
          )}
        </Card>

        <Card title="Chemins et fonctionnalités" icon={<Database size={17} />}>
          <div className="kv-list">
            {info?.paths && Object.entries(info.paths).map(([k, v]) => (
              <div className="kv-row" key={k}><span>{k}</span><strong className="mono" style={{ fontWeight: 500, fontSize: 12, textAlign: 'right', wordBreak: 'break-all' }}>{String(v)}</strong></div>
            ))}
            {info?.features && (
              <div className="kv-row">
                <span>Fonctionnalités actives</span>
                <span className="row-wrap" style={{ justifyContent: 'flex-end' }}>
                  {Object.entries(info.features).filter(([, v]) => v).map(([k]) => <Badge key={k} tone="success">{k}</Badge>)}
                </span>
              </div>
            )}
          </div>
        </Card>
      </div>

      <div className="stack">
        <Card title="Aide-mémoire" icon={<Info size={17} />}>
          <div className="stack">
            <div>
              <strong>Conversion</strong>
              <p className="muted small" style={{ margin: '4px 0 0' }}>Choisissez un modèle .pth (ou .onnx), ajoutez l’index FAISS de la voix pour améliorer la similarité, ajustez la transposition selon le genre de la voix source/cible (souvent ±12 demi-tons), la méthode d’index et la protection des consonnes.</p>
            </div>
            <div>
              <strong>Entraînement</strong>
              <p className="muted small" style={{ margin: '4px 0 0' }}>10 à 30 minutes de voix propre suffisent. Le pipeline complet enchaîne prétraitement, F0, HuBERT, index et GAN. Les checkpoints permettent de reprendre après une annulation ou une coupure.</p>
            </div>
            <div>
              <strong>Temps réel</strong>
              <p className="muted small" style={{ margin: '4px 0 0' }}>Utilisez un casque pour éviter l’effet Larsen. La latence dépend du matériel : un GPU CUDA est fortement recommandé, le CPU reste utilisable pour tester.</p>
            </div>
            <div>
              <strong>Qualité audio</strong>
              <p className="muted small" style={{ margin: '4px 0 0' }}>Les entrées 44,1/48 kHz donnent les meilleurs résultats avec les modèles 48 kHz. Les modèles 32/40 kHz sont rééchantillonnés automatiquement à la volée.</p>
            </div>
          </div>
        </Card>
        <Card title="Raccourcis utiles" icon={<Terminal size={17} />}>
          <div className="kv-list">
            <div className="kv-row"><span>Backend API</span><strong className="mono" style={{ fontSize: 12 }}>http://127.0.0.1:7865</strong></div>
            <div className="kv-row"><span>Documentation interactive</span><strong><a href="http://127.0.0.1:7865/docs" target="_blank" rel="noreferrer">/docs (Swagger)</a></strong></div>
            <div className="kv-row"><span>Santé du moteur</span><strong><a href="http://127.0.0.1:7865/api/health" target="_blank" rel="noreferrer">/api/health</a></strong></div>
            <div className="kv-row"><span>Fichiers produits</span><strong className="mono" style={{ fontSize: 12 }}>outputs/</strong></div>
            <div className="kv-row"><span>Journaux</span><strong className="mono" style={{ fontSize: 12 }}>logs/</strong></div>
          </div>
        </Card>
      </div>
    </div>
  );
}
