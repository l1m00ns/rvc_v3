import React, { useEffect, useState } from 'react';
import { Route, Routes } from 'react-router-dom';
import Layout from './components/Layout';
import { resolveApiBase } from './api';
import { Spinner } from './components/ui';
import Dashboard from './pages/Dashboard';
import Convert from './pages/Convert';
import Song from './pages/Song';
import Realtime from './pages/Realtime';
import Camera from './pages/Camera';
import Models from './pages/Models';
import Train from './pages/Train';
import Separate from './pages/Separate';
import Tools from './pages/Tools';
import Outputs from './pages/Outputs';
import Resources from './pages/Resources';
import VirtualAudio from './pages/VirtualAudio';
import Settings from './pages/Settings';

export default function App() {
  const [ready, setReady] = useState(false);
  useEffect(() => {
    resolveApiBase().finally(() => setReady(true));
  }, []);

  if (!ready) {
    return (
      <div style={{ height: '100vh', display: 'grid', placeItems: 'center' }}>
        <Spinner label="Connexion au moteur RVC Studio…" />
      </div>
    );
  }

  return (
    <Routes>
      <Route element={<Layout />}>
        <Route path="/" element={<Dashboard />} />
        <Route path="/convert" element={<Convert />} />
        <Route path="/song" element={<Song />} />
        <Route path="/realtime" element={<Realtime />} />
        <Route path="/camera" element={<Camera />} />
        <Route path="/models" element={<Models />} />
        <Route path="/train" element={<Train />} />
        <Route path="/separate" element={<Separate />} />
        <Route path="/tools" element={<Tools />} />
        <Route path="/outputs" element={<Outputs />} />
        <Route path="/resources" element={<Resources />} />
        <Route path="/virtual-audio" element={<VirtualAudio />} />
        <Route path="/settings" element={<Settings />} />
        <Route path="*" element={<Dashboard />} />
      </Route>
    </Routes>
  );
}
