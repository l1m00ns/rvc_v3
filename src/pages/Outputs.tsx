import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Archive,
  AudioLines,
  Download,
  ExternalLink,
  FileBox,
  FolderOpen,
  Play,
  RefreshCw,
  Search,
  Trash2,
} from 'lucide-react';
import { apiGet, apiPost, errorMessage, fileUrl } from '../api';
import {
  AudioPlayer,
  Badge,
  Button,
  Card,
  EmptyState,
  IconButton,
  Modal,
  Notice,
  Spinner,
  cls,
  formatBytes,
  formatTimeAgo,
  useToast,
} from '../components/ui';

const CATEGORY_LABELS: Record<string, string> = {
  all: 'Tout',
  conversions: 'Conversions',
  batch: 'Lots',
  separation: 'Séparations',
  tools: 'Outils',
  songs: 'Chansons',
  camera: 'Caméra',
  root: 'Racine',
};

export default function Outputs() {
  const toast = useToast();
  const [files, setFiles] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [category, setCategory] = useState('all');
  const [query, setQuery] = useState('');
  const [preview, setPreview] = useState<any | null>(null);
  const [deleting, setDeleting] = useState<any | null>(null);

  const load = useCallback(async (silent = false) => {
    if (silent) setRefreshing(true);
    else setLoading(true);
    try {
      const res = await apiGet('/api/outputs?limit=600');
      setFiles(res.files || []);
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, [toast]);

  useEffect(() => {
    load();
  }, [load]);

  const categories = useMemo(() => {
    const found = Array.from(new Set(files.map((f) => f.category)));
    const ordered = ['all', ...['conversions', 'batch', 'separation', 'tools'].filter((c) => found.includes(c)), ...found.filter((c) => !['conversions', 'batch', 'separation', 'tools'].includes(c))];
    return ordered;
  }, [files]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return files.filter((f) => {
      if (category !== 'all' && f.category !== category) return false;
      if (!q) return true;
      return `${f.name} ${f.rel_path}`.toLowerCase().includes(q);
    });
  }, [files, category, query]);

  const totalSize = useMemo(() => filtered.reduce((s, f) => s + (f.size_bytes || 0), 0), [filtered]);

  const remove = async () => {
    if (!deleting) return;
    try {
      await apiPost('/api/outputs/delete', { rel_path: deleting.rel_path });
      toast.success('Fichier supprimé');
      setDeleting(null);
      await load(true);
    } catch (err) {
      toast.error(errorMessage(err));
    }
  };

  const iconFor = (f: any) => {
    if (f.ext === 'zip') return <Archive size={15} />;
    if (f.kind === 'audio') return <AudioLines size={15} />;
    return <FileBox size={15} />;
  };

  if (loading) {
    return (
      <div className="page-stack">
        <Card><Spinner label="Chargement des fichiers…" /></Card>
      </div>
    );
  }

  return (
    <div className="page-stack">
      <div className="toolbar">
        <div className="row-wrap">
          {categories.map((c) => (
            <button key={c} className={cls('tab', category === c && 'is-active')} style={{ border: '1px solid var(--border)', background: category === c ? undefined : 'rgba(16,24,35,0.6)' }} onClick={() => setCategory(c)}>
              {CATEGORY_LABELS[c] || c}
              {c !== 'all' && <span className="muted small">{files.filter((f) => f.category === c).length}</span>}
            </button>
          ))}
        </div>
        <div className="row-wrap">
          <div className="search-box">
            <Search size={15} />
            <input className="input" placeholder="Rechercher un fichier…" value={query} onChange={(e) => setQuery(e.target.value)} />
          </div>
          <Button variant="secondary" icon={<RefreshCw size={15} />} loading={refreshing} onClick={() => load(true)}>
            Rafraîchir
          </Button>
        </div>
      </div>

      <Card
        title="Fichiers produits"
        icon={<FolderOpen size={17} />}
        subtitle={`${filtered.length} fichier(s) · ${formatBytes(totalSize)} · conservés localement dans outputs/`}
      >
        {filtered.length === 0 ? (
          <EmptyState
            icon={<FolderOpen size={24} />}
            title={files.length === 0 ? 'Aucun fichier produit' : 'Aucun résultat'}
            description={
              files.length === 0
                ? 'Lancez une conversion, une séparation ou un outil audio : les résultats seront enregistrés ici et resteront disponibles.'
                : 'Changez de catégorie ou modifiez votre recherche.'
            }
          />
        ) : (
          <div className="stack-sm">
            {filtered.map((f) => (
              <div className="dataset-row" key={f.rel_path} style={{ padding: '9px 11px' }}>
                <span className="audio-icon" style={{ width: 34, height: 34, flex: '0 0 auto' }}>{iconFor(f)}</span>
                <div className="main-col">
                  <strong title={f.name}>{f.name}</strong>
                  <span>
                    {CATEGORY_LABELS[f.category] || f.category} · {formatBytes(f.size_bytes)} · {formatTimeAgo(f.modified_at)}
                    {f.ext && f.ext !== 'wav' ? ` · ${f.ext.toUpperCase()}` : ''}
                  </span>
                </div>
                {f.kind === 'audio' && <Badge tone="info">Audio</Badge>}
                {f.ext === 'zip' && <Badge tone="violet">Archive</Badge>}
                {f.kind === 'audio' && (
                  <IconButton title="Écouter" onClick={() => setPreview(f)}>
                    <Play size={16} />
                  </IconButton>
                )}
                <a className="icon-btn" title="Télécharger" href={fileUrl(f.url)} download={f.name} target="_blank" rel="noreferrer">
                  <Download size={16} />
                </a>
                <a className="icon-btn" title="Ouvrir dans un onglet" href={fileUrl(f.url)} target="_blank" rel="noreferrer">
                  <ExternalLink size={16} />
                </a>
                <IconButton title="Supprimer" className="is-danger" onClick={() => setDeleting(f)}>
                  <Trash2 size={16} />
                </IconButton>
              </div>
            ))}
          </div>
        )}
      </Card>

      <Modal
        open={!!preview}
        onClose={() => setPreview(null)}
        title={preview?.name || 'Lecture'}
        footer={<Button variant="secondary" onClick={() => setPreview(null)}>Fermer</Button>}
      >
        {preview && (
          <div className="stack">
            <AudioPlayer src={preview.url} filename={preview.name} subtitle={`${formatBytes(preview.size_bytes)} · ${preview.rel_path}`} />
            <Notice tone="info">Le fichier est stocké dans <span className="mono">outputs/{preview.rel_path}</span>. Vous pouvez aussi l’ouvrir dans votre lecteur externe.</Notice>
          </div>
        )}
      </Modal>

      <Modal
        open={!!deleting}
        onClose={() => setDeleting(null)}
        title="Supprimer le fichier"
        footer={
          <>
            <Button variant="secondary" onClick={() => setDeleting(null)}>Annuler</Button>
            <Button variant="danger" icon={<Trash2 size={15} />} onClick={remove}>Supprimer</Button>
          </>
        }
      >
        <p>Supprimer définitivement <strong>{deleting?.name}</strong> ({formatBytes(deleting?.size_bytes)}) ?</p>
      </Modal>
    </div>
  );
}
