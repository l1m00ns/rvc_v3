# RVC Studio

Suite complète de conversion vocale **RVC** (Retrieval-based Voice Conversion), réimplémentée de zéro avec un **backend Python** et une interface **Rust + Tauri** (React/TypeScript). Elle réunit les fonctions de [RVC WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) (entraînement, index FAISS, outils audio) et de [VCClient](https://github.com/w-okada/voice-changer) (temps réel, modèles ONNX, catalogue Hugging Face, voix virtuelle).

> Interface en français, thème sombre « premium » : boutons 3D avec halo lumineux (bloom), cartes en verre dépoli, icônes Lucide.

---

## Fonctionnalités

| Domaine | Ce que fait RVC Studio |
|---|---|
| **Conversion** | Voix-à-voix simple ou par lots (ZIP), `.pth` et `.onnx`, index FAISS, pitch, formant, protection des consonnes, mélange RMS, 6 formats de sortie (WAV/FLAC/MP3/OGG/M4A/OPUS) |
| **Chanson → RVC** | Un seul onglet pour transformer la voix d’un MP3 : séparation UVR MDX-Net (voix/instrumental) → conversion RVC de la voix → remixage et encodage automatiques |
| **Temps réel** | WebSocket `/ws/realtime`, micro 16 kHz par AudioWorklet, blocs 400 ms avec contexte et crossfade, sortie 48 kHz, changements de paramètres à chaud. Optimisé (pas de padding superflu, préchargement des modèles) |
| **Caméra Studio** | Face swap en direct à partir d’**une seule photo** : SCRFD 10G (détection), ArcFace R50 (identité), InSwapper 128 avec matrice `emap` extraite du modèle ONNX. 100 % local, modèles téléchargés à la demande (~840 Mo) |
| **Modèles** | Bibliothèque avec **icône et couleur par modèle**, favoris, tags, notes, index associé, import en masse (fichiers + ZIP), import de dossier local, **import par lien Hugging Face** (détection automatique des `.pth/.onnx/.index`), catalogue VCClient `wok000/vcclient_model`, export ONNX, extraction de petit modèle, fusion alpha de deux modèles |
| **Entraînement** | Expériences v1/v2 (32/40/48 kHz, avec/sans F0), dataset multi-locuteurs (dépôt de fichiers ou dossier local), pipeline en 5 étapes (prétraitement/Slicer, F0, HuBERT, index FAISS, GAN), logs en direct, courbes de perte, **temps restant estimé**, reprise après annulation, sauvegardes périodiques, poids pré-entraînés |
| **F0** | **Harvest (pyworld)** par défaut (qualité studio), RMVPE (rapide), DIO, PM/PYIN, CREPE et FCPE (optionnels). Analyse F0 avec courbe et statistiques |
| **Séparation vocale** | UVR MDX-Net ONNX via `audio-separator` (4 modèles), repli DSP pur si indisponible |
| **Outils audio** | Découpe par silences / segments fixes / N parties, fusion ordonnée, conversion, rééchantillonnage, transposition, gain, normalisation, fondus, analyse F0 |
| **Voix virtuelle** | Détection des périphériques audio et **installation automatique de VB-CABLE** (pilote gratuit VB-Audio, téléchargement officiel puis lancement élevé UAC), guide de routage micro → CABLE Input → CABLE Output |
| **Ressources & dépendances** | Téléchargement des poids (HuBERT, RMVPE, pré-entraînés v1/v2, UVR) avec reprise, **vérification des dépendances à chaque lancement** et installation pip **uniquement à la demande** par fonctionnalité (onglet Ressources) |
| **Fichiers** | Tout résultat est conservé dans `outputs/` (catégories : conversions, lots, séparations, outils, chansons, caméra), écoute, téléchargement, suppression |
| **Bureau** | Coque Tauri 2 : lance le backend Python en sous-processus, port 7865 (ou port libre), commandes `backend_info` / `restart_backend`, arrêt propre à la fermeture, CSP verrouillée |

---

## Démarrage rapide (Windows)

1. Double-cliquez sur **`Start.bat`**.
   - Crée `.venv` et installe `requirements.txt` si nécessaire ;
   - vérifie les dépendances à chaque lancement ;
   - compile l’interface si `dist/` est absent ;
   - lance l’application de bureau **RVC Studio** (`src-tauri/target/release/rvc-studio.exe`) si elle est compilée, sinon démarre le backend Python et ouvre `http://127.0.0.1:7865/`.
2. Au premier usage, ouvrez **Ressources** pour installer les poids manquants (HuBERT et RMVPE sont requis ; pré-entraînés pour l’entraînement). Tous les autres composants (modèles UVR, modèles Caméra, VB-CABLE, dépendances optionnelles) s’installent automatiquement au moment où vous les utilisez.
3. **`Stop.bat`** arrête l’application et le backend.

### Lancement manuel

```powershell
# Backend (API + interface compilée)
.venv\Scripts\python.exe -m backend.main          # http://127.0.0.1:7865 — docs : /docs

# Développement frontend (proxy Vite vers 7865)
npm install
npm run dev                                        # http://127.0.0.1:1420

# Application de bureau Tauri (dev / release)
npm run tauri:dev
npm run tauri:build
```

> `parselmouth` (PM) est optionnel : sans lui, la méthode PM utilise automatiquement PYIN. `torchcrepe` et `torchfcpe` sont optionnels et installables depuis **Ressources → Dépendances**.

---

## Architecture

```
backend/                 Backend Python (FastAPI + Uvicorn)
  api/                   Routes REST + WebSockets (/ws/realtime, /ws/camera)
  core/                  Config, jobs en arrière-plan, audio, modèles, assets,
                         dépendances, VB-CABLE, chanson (song), caméra, ressources
  rvc/                   Cœur RVC : modèles, RMVPE, F0 (Harvest/pyworld…), HuBERT,
                         index FAISS, inférence, export ONNX, séparation UVR, temps réel
  rvc/trainer/           Dataset/Slicer, mel, pertes, entraînement GAN complet
src/                     Interface React + TypeScript (Vite)
  pages/                 Dashboard, Convert, Song, Realtime, Camera, Models, Train,
                         Separate, Tools, Outputs, Resources, VirtualAudio, Settings
  components/            Layout, composants UI, styles premium (styles.css + premium.css)
src-tauri/               Coque bureau Rust/Tauri 2 (src/lib.rs, tauri.conf.json, icônes)
assets/                  Modèles et poids téléchargés (non versionnés) :
  hubert_base/ rmvpe/ pretrained_v2/ weights/ onnx/ indices/ uvr/ camera/ bin/ffmpeg.exe
outputs/                 Résultats audio (servis sur /files) — non versionnés
logs/                    Journaux et expériences d’entraînement — non versionnés
config/                  Réglages utilisateur (settings.json) — non versionné
models/registry.json     Métadonnées de la bibliothèque (icônes, couleurs, favoris…)
```

### API principale

- `GET /api/health`, `/api/system/info`, `/api/dashboard`, `/api/settings`
- `POST /api/convert`, `/api/convert/batch`, `/api/song/convert`, `/api/separate`
- `POST /api/tools/split|merge|process|analyze-f0`
- `GET/POST/PATCH/DELETE /api/models…`, `/api/indices…`, `/api/catalog/remote`, `/api/catalog/inspect-url`, `/api/catalog/import-url`
- `GET/POST /api/training/experiments…` (dataset, preprocess, f0, features, index, train, auto-train, logs)
- `GET /api/deps`, `POST /api/deps/install`
- `GET /api/virtual-audio/status`, `POST /api/virtual-audio/install`
- `GET /api/camera/status`, `POST /api/camera/install`, `/api/camera/targets`
- `GET /api/assets`, `POST /api/assets/{id}/download`
- `GET /api/jobs`, `GET /api/jobs/{id}`, `POST /api/jobs/{id}/cancel`
- WebSockets : `/ws/realtime` (audio PCM float32 16 kHz ↔ `out_sr`), `/ws/camera` (JPEG ↔ JPEG)

---

## Format des modèles

- **`.pth`** : checkpoints RVC v1/v2 (petits modèles d’inférence avec `config`/`weight`). Les gros checkpoints d’entraînement peuvent être importés puis convertis via « Extraire un petit modèle ».
- **`.onnx`** : exports officiels VCClient ou exports RVC Studio (`application=VC_CLIENT`, métadonnées v2.1) ; entrées/sorties détectées dynamiquement.
- **`.index`** : index FAISS de similarité (optionnel, améliore la ressemblance).

## Limites connues et points honnêtes

- **Sans GPU CUDA**, la conversion reste utilisable mais lente : ~5–6× le temps réel pour une conversion 48 kHz, et ~1,7 s par bloc de 400 ms en temps réel (contre ~0,1 s avec un GPU). La Caméra Studio tourne à ~0,3 image/s sur CPU (fluide sur GPU CUDA).
- Le moteur **Beatrice v2** de VCClient est propriétaire et n’est **pas** inclus : le temps réel utilise le pipeline RVC.
- **VB-CABLE** n’est pas redistribué : `Start.bat`/l’interface télécharge le pilote officiel VB-Audio et lance son installateur (fenêtre UAC administrateur requise, redémarrage conseillé). L’installation réelle n’a pas pu être exécutée dans l’environnement de développement (pas de validation UAC automatisée).
- **Caméra Studio** : les modèles InsightFace (SCRFD, ArcFace, InSwapper) sont téléchargés à la demande depuis leurs sources publiques et soumis à leurs licences d’origine (usage recherche / non commercial pour InSwapper). Utilisez cette fonction de manière responsable, avec le consentement des personnes concernées.
- La caméra nécessite l’autorisation de l’OS/WebView ; elle n’a pas pu être testée avec un vrai flux webcam dans l’environnement de développement (le pipeline WebSocket a été validé avec des images réelles).
- Les modèles **pré-entraînés 48 kHz** uniquement ont été téléchargés dans cet environnement ; les variantes 32/40 kHz s’installent depuis **Ressources**.
- Les gros fichiers (`assets/`, `outputs/`, `logs/`, `.venv/`, `node_modules/`) ne sont **pas versionnés** sur Git. Après un clone, lancez `Start.bat` puis installez les ressources depuis l’interface.
- Dépôts Hugging Face privés : définissez la variable d’environnement `HF_TOKEN` avant de lancer RVC Studio.

## Vérifications effectuées

- RMVPE et **Harvest (pyworld)** comparés sur voix synthétique (médiane 160,6 Hz vs 160,0 Hz attendue).
- Entraînement RVC v2 40 kHz de bout en bout (1 époque), conversion du modèle entraîné, export ONNX + vérification ONNX Runtime.
- Conversion API simple et par lots, séparation UVR réelle (`UVR-MDX-NET-Inst_HQ_3.onnx`).
- **Chanson → RVC** : test complet 4 s (séparation UVR 30 s, conversion Harvest, mix stereo MP3 servi par `/files`).
- **Temps réel WebSocket** : handshake, préchargement, blocs convertis (~1,7 s/bloc sur CPU), config à chaud, flush, stats, ping, stop.
- **Caméra Studio** : téléchargement des 3 modèles ONNX, détection de visages (score 0,88/0,83), extraction `emap`, upload photo source, swap via WebSocket vérifié visuellement sur deux photos réelles.
- **Hugging Face** : analyse d’un dossier (`wok000/vcclient_model/tree/main/rvc` → 33 fichiers) et d’un dépôt complet (155 fichiers), erreurs de lien gérées.
- Import en masse (ZIP, fichiers, dossier), métadonnées icône/couleur, détection VB-CABLE et périphériques audio (6 périphériques détectés).
- Compilation frontend (`tsc --noEmit` + `vite build`) et coque Tauri (`cargo check`, `cargo build --release`).

## Licence et crédits

Voir [`NOTICE`](NOTICE). RVC Studio est une réimplémentation indépendante, inspirée des projets open source RVC WebUI (MIT) et VCClient (MIT). Les modèles et pilotes tiers conservent leurs licences respectives.
