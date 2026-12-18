//! RVC Studio — Tauri desktop shell.
//!
//! La coque Rust démarre le backend Python (FastAPI/Uvicorn) dans un
//! sous-processus, expose son adresse à l'interface via la commande
//! `backend_info`, permet de le redémarrer (`restart_backend`) et l'arrête
//! proprement à la fermeture de l'application.

use serde::Serialize;
use std::fs::OpenOptions;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tauri::{Manager, RunEvent, State};

#[cfg(windows)]
use std::os::windows::process::CommandExt;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const DEFAULT_PORT: u16 = 7865;
const READY_TIMEOUT_SECS: u64 = 180;

#[derive(Clone, Serialize)]
pub struct BackendInfo {
    pub url: String,
    pub port: u16,
    pub running: bool,
    /// True when the app attached to a backend that was already running.
    pub attached: bool,
    pub root: String,
    pub log_path: String,
    pub pid: Option<u32>,
    pub mode: String,
    pub python: String,
}

enum Phase {
    Starting,
    Ready(BackendInfo),
    Failed(String),
}

struct Inner {
    phase: Phase,
    child: Option<Child>,
    root: PathBuf,
}

pub struct BackendManager {
    inner: Mutex<Inner>,
    cv: Condvar,
}

fn log_tail(path: &Path, max_lines: usize) -> String {
    let content = std::fs::read_to_string(path).unwrap_or_default();
    let lines: Vec<&str> = content.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join("\n")
}

fn resolve_root() -> PathBuf {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(env_root) = std::env::var("RVC_STUDIO_ROOT") {
        if !env_root.trim().is_empty() {
            candidates.push(PathBuf::from(env_root));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.clone());
        if let Some(parent) = cwd.parent() {
            candidates.push(parent.to_path_buf());
            if let Some(grand) = parent.parent() {
                candidates.push(grand.to_path_buf());
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent().map(|p| p.to_path_buf());
        for _ in 0..6 {
            if let Some(d) = dir.clone() {
                candidates.push(d.clone());
                dir = d.parent().map(|p| p.to_path_buf());
            } else {
                break;
            }
        }
    }
    for candidate in &candidates {
        if candidate.join("backend").join("main.py").is_file() {
            return candidate.clone();
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn resolve_python(root: &Path) -> (String, bool) {
    let candidates = [
        root.join(".venv").join("Scripts").join("python.exe"),
        root.join("venv").join("Scripts").join("python.exe"),
        root.join(".venv").join("bin").join("python"),
        root.join("venv").join("bin").join("python"),
    ];
    for c in candidates {
        if c.is_file() {
            return (c.to_string_lossy().to_string(), true);
        }
    }
    // Fall back to the Python available on PATH.
    ("python".to_string(), false)
}

fn port_is_free(port: u16) -> bool {
    TcpListener::bind(("127.0.0.1", port)).is_ok()
}

fn free_ephemeral_port() -> Option<u16> {
    TcpListener::bind(("127.0.0.1", 0))
        .ok()
        .and_then(|l| l.local_addr().ok())
        .map(|a| a.port())
}

/// Small blocking HTTP probe for the FastAPI health endpoint.
fn health_check(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = match TcpStream::connect_timeout(&addr, Duration::from_millis(350)) {
        Ok(s) => s,
        Err(_) => return false,
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(600)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(350)));
    let req = format!(
        "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAccept: application/json\r\nConnection: close\r\n\r\n"
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = String::new();
    let mut tmp = [0u8; 2048];
    loop {
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                buf.push_str(&String::from_utf8_lossy(&tmp[..n]));
                if buf.len() > 16384 || buf.contains("\"status\"") {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    buf.contains(" 200 ") && buf.contains("\"status\":\"ok\"") && buf.contains("\"version\"")
}

impl BackendManager {
    pub fn new(root: PathBuf) -> Self {
        Self {
            inner: Mutex::new(Inner {
                phase: Phase::Starting,
                child: None,
                root,
            }),
            cv: Condvar::new(),
        }
    }

    fn set_failed(&self, message: String) -> String {
        let mut guard = self.inner.lock().unwrap();
        guard.phase = Phase::Failed(message.clone());
        self.cv.notify_all();
        message
    }

    fn kill_child_locked(guard: &mut Inner) {
        if let Some(mut child) = guard.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    /// Start (or restart) the Python backend and wait until it is healthy.
    pub fn start_backend(&self) -> Result<BackendInfo, String> {
        let root = {
            let mut guard = self.inner.lock().unwrap();
            Self::kill_child_locked(&mut guard);
            guard.phase = Phase::Starting;
            self.cv.notify_all();
            guard.root.clone()
        };

        // 1. An RVC Studio backend may already be listening on the default port
        //    (for example started manually with `python -m backend.main`).
        if health_check(DEFAULT_PORT) {
            let log_path = root.join("logs").join("desktop_backend.log");
            let info = BackendInfo {
                url: format!("http://127.0.0.1:{DEFAULT_PORT}"),
                port: DEFAULT_PORT,
                running: true,
                attached: true,
                root: root.to_string_lossy().to_string(),
                log_path: log_path.to_string_lossy().to_string(),
                pid: None,
                mode: "attached".to_string(),
                python: String::new(),
            };
            let mut guard = self.inner.lock().unwrap();
            guard.phase = Phase::Ready(info.clone());
            self.cv.notify_all();
            return Ok(info);
        }

        // 2. Pick a port.
        let port = if port_is_free(DEFAULT_PORT) {
            DEFAULT_PORT
        } else {
            free_ephemeral_port().ok_or_else(|| "Aucun port local disponible".to_string())?
        };

        // 3. Prepare log file and Python interpreter.
        let logs_dir = root.join("logs");
        let _ = std::fs::create_dir_all(&logs_dir);
        let log_path = logs_dir.join("desktop_backend.log");
        let (python, explicit) = resolve_python(&root);
        if !explicit {
            // Make sure `python` actually exists before spawning.
            let mut check = Command::new(&python);
            check
                .arg("--version")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            #[cfg(windows)]
            check.creation_flags(CREATE_NO_WINDOW);
            if check.status().is_err() {
                return Err(self.set_failed(format!(
                    "Python introuvable. Créez l'environnement .venv dans {} (python -m venv .venv && .venv\\Scripts\\pip install -r requirements.txt).",
                    root.display()
                )));
            }
        }

        let stdout = OpenOptions::new().create(true).append(true).open(&log_path);
        let stderr = OpenOptions::new().create(true).append(true).open(&log_path);
        let (stdout, stderr) = match (stdout, stderr) {
            (Ok(a), Ok(b)) => (a, b),
            _ => {
                return Err(self.set_failed(format!(
                    "Impossible d'ouvrir le journal du backend : {}",
                    log_path.display()
                )))
            }
        };
        if let Ok(mut f) = OpenOptions::new().append(true).open(&log_path) {
            let ts = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
            let _ = writeln!(f, "\n===== Démarrage RVC Studio ({ts}) — port {port} — Python: {python} =====");
        }

        let mut cmd = Command::new(&python);
        cmd.arg("-m")
            .arg("backend.main")
            .current_dir(&root)
            .env("RVC_HOST", "127.0.0.1")
            .env("RVC_PORT", port.to_string())
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .stdin(Stdio::null())
            .stdout(Stdio::from(stdout))
            .stderr(Stdio::from(stderr));
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                return Err(self.set_failed(format!(
                    "Impossible de lancer le backend Python ({python}) : {err}"
                )));
            }
        };
        let pid = child.id();
        {
            let mut guard = self.inner.lock().unwrap();
            guard.child = Some(child);
        }

        // 4. Wait for /api/health.
        let started = Instant::now();
        let timeout = Duration::from_secs(READY_TIMEOUT_SECS);
        loop {
            if health_check(port) {
                let info = BackendInfo {
                    url: format!("http://127.0.0.1:{port}"),
                    port,
                    running: true,
                    attached: false,
                    root: root.to_string_lossy().to_string(),
                    log_path: log_path.to_string_lossy().to_string(),
                    pid: Some(pid),
                    mode: "sidecar".to_string(),
                    python: python.clone(),
                };
                let mut guard = self.inner.lock().unwrap();
                guard.phase = Phase::Ready(info.clone());
                self.cv.notify_all();
                return Ok(info);
            }

            // Did the process exit before becoming ready?
            let exited = {
                let mut guard = self.inner.lock().unwrap();
                match guard.child.as_mut() {
                    Some(c) => match c.try_wait() {
                        Ok(Some(status)) => Some(Some(status.code())),
                        Ok(None) => None,
                        Err(_) => None,
                    },
                    None => Some(None),
                }
            };
            if let Some(code) = exited {
                let mut guard = self.inner.lock().unwrap();
                guard.child = None;
                drop(guard);
                let tail = log_tail(&log_path, 25);
                let code_txt = code.flatten().map(|c| c.to_string()).unwrap_or_else(|| "?".to_string());
                return Err(self.set_failed(format!(
                    "Le backend Python s'est arrêté au démarrage (code {code_txt}).\nDernières lignes du journal :\n{tail}"
                )));
            }

            if started.elapsed() > timeout {
                let mut guard = self.inner.lock().unwrap();
                Self::kill_child_locked(&mut guard);
                drop(guard);
                let tail = log_tail(&log_path, 25);
                return Err(self.set_failed(format!(
                    "Le backend Python n'a pas répondu après {READY_TIMEOUT_SECS} s.\nDernières lignes du journal :\n{tail}"
                )));
            }
            std::thread::sleep(Duration::from_millis(350));
        }
    }

    /// Block until the backend is ready, failed, or the timeout expires.
    pub fn wait_info(&self) -> Result<BackendInfo, String> {
        let deadline = Instant::now() + Duration::from_secs(READY_TIMEOUT_SECS + 5);
        let mut guard = self.inner.lock().unwrap();
        loop {
            match &guard.phase {
                Phase::Ready(info) => return Ok(info.clone()),
                Phase::Failed(message) => return Err(message.clone()),
                Phase::Starting => {
                    let now = Instant::now();
                    if now >= deadline {
                        return Err("Le backend Python met trop de temps à démarrer.".to_string());
                    }
                    let (g, _) = self.cv.wait_timeout(guard, Duration::from_millis(500)).unwrap();
                    guard = g;
                }
            }
        }
    }

    pub fn shutdown(&self) {
        let mut guard = self.inner.lock().unwrap();
        Self::kill_child_locked(&mut guard);
        if let Phase::Ready(info) = &guard.phase {
            if !info.attached {
                guard.phase = Phase::Starting;
            }
        }
    }
}

#[tauri::command]
async fn backend_info(manager: State<'_, Arc<BackendManager>>) -> Result<BackendInfo, String> {
    let mgr = manager.inner().clone();
    tauri::async_runtime::spawn_blocking(move || mgr.wait_info())
        .await
        .map_err(|e| format!("Erreur interne : {e}"))?
}

#[tauri::command]
async fn restart_backend(manager: State<'_, Arc<BackendManager>>) -> Result<BackendInfo, String> {
    let mgr = manager.inner().clone();
    tauri::async_runtime::spawn_blocking(move || mgr.start_backend())
        .await
        .map_err(|e| format!("Erreur interne : {e}"))?
}

pub fn run() {
    let root = resolve_root();
    let manager = Arc::new(BackendManager::new(root));
    let setup_manager = manager.clone();

    let app = tauri::Builder::default()
        .manage(manager)
        .invoke_handler(tauri::generate_handler![backend_info, restart_backend])
        .setup(move |_app| {
            let mgr = setup_manager.clone();
            std::thread::spawn(move || {
                let _ = mgr.start_backend();
            });
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("Erreur au lancement de RVC Studio");

    app.run(move |app_handle, event| {
        if let RunEvent::Exit = event {
            if let Some(mgr) = app_handle.try_state::<Arc<BackendManager>>() {
                mgr.shutdown();
            }
        }
    });
}
