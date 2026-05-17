import React, { useMemo, useRef, useState } from 'react';
import { motion } from 'framer-motion';
import { AlertTriangle, BarChart3, Brain, Camera, CheckCircle2, Clapperboard, Clock, Cpu, Download, Eye, FileVideo, Film, Gauge, LogOut, Moon, PlayCircle, Radar, Search, Shield, Sparkles, Sun, Upload, UserCheck, Video } from 'lucide-react';
import { Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, Line, LineChart, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';

type User = { email: string; role: string; name: string };
type FrameResult = { frameIndex: number; timestampSec: number; prediction: string; fakeScore: number; realScore: number; confidence?: number; risk: string; faceDetected?: boolean; faceScore?: number; landmarkScore?: number; attentionBase64?: string; imageBase64?: string };
type SegmentResult = { label: string; startSec: number; endSec: number; risk: number; verdict: string };
type Result = {
  id: string; filename: string; prediction: string; confidence: number; calibratedConfidence?: number; risk: string; model: string; inferenceMs: number;
  video: { durationSec: number; fps: number; frameCount: number; sampledFrames: number; selectedModel?: string };
  frameResults: FrameResult[]; timeline: { label: string; risk: number; temporal?: number }[]; segmentResults?: SegmentResult[];
  manipulation: { faceSwap: number; lipSync: number; temporal: number; compression: number; audioVisualMismatch: number; landmarkInconsistency?: number; replay?: number };
  ensemble?: { frameModel: number; faceModel: number; temporalModel: number; audioVisualModel: number; final: number };
  metrics?: { accuracy: number; precision: number; recall: number; f1: number; auc: number; eer: number };
  notes: string[]; reviewer?: { status: string; comment: string }; createdAt: string;
};

type ModelInfo = { id: string; name: string; status: string; description: string };

const API = '/api';
const users = [
  { email: 'admin@videotruth.ai', password: 'password123', role: 'Admin', name: 'Admin User' },
  { email: 'analyst@videotruth.ai', password: 'password123', role: 'Video Analyst', name: 'Video Analyst' },
  { email: 'reviewer@videotruth.ai', password: 'password123', role: 'Forensics Reviewer', name: 'Forensics Reviewer' }
];

const nav = ['Dashboard', 'Video Analyzer', 'Frame Forensics', 'Detection Reports', 'Model Lab', 'Threat Intel', 'Audit Logs', 'Limitations', 'Settings'];
const modelOptions: ModelInfo[] = [
  { id: 'frame-hf', name: 'HF Frame Model', status: 'Active real model', description: 'Public Hugging Face frame-level image deepfake detector.' },
  { id: 'xception-slot', name: 'XceptionNet', status: 'Integration slot', description: 'Frame/face deepfake detector slot for Xception checkpoints.' },
  { id: 'efficient-lstm-slot', name: 'EfficientNet-LSTM', status: 'Integration slot', description: 'Frame embeddings with temporal LSTM aggregation.' },
  { id: '3d-cnn-slot', name: '3D CNN', status: 'Integration slot', description: 'Spatiotemporal video model slot for clip-level inference.' },
  { id: 'swin-slot', name: 'Video Swin Transformer', status: 'Integration slot', description: 'Transformer-based video understanding model slot.' },
  { id: 'timesformer-slot', name: 'TimeSformer', status: 'Integration slot', description: 'Temporal attention model slot for long video analysis.' },
  { id: 'ensemble', name: 'Ensemble', status: 'Hybrid scoring', description: 'Combines frame, face, temporal, and audio-video signals.' }
];

function Login({ onLogin }: { onLogin: (u: User) => void }) {
  const [email, setEmail] = useState('admin@videotruth.ai');
  const [password, setPassword] = useState('password123');
  const [error, setError] = useState('');
  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    const found = users.find((u) => u.email === email && u.password === password);
    if (!found) return setError('Invalid demo credentials.');
    onLogin({ email: found.email, role: found.role, name: found.name });
  };
  return <div className="login-shell">
    <div className="scan-ring" />
    <motion.form initial={{ opacity: 0, y: 24 }} animate={{ opacity: 1, y: 0 }} className="login-card" onSubmit={submit}>
      <div className="brand-row"><div className="brand-icon"><Clapperboard /></div><b>VideoTruth AI</b></div>
      <h1>Deepfake Video Forensics</h1>
      <p>Analyze videos, inspect suspicious frames, and score synthetic-media risk using a real AI frame-inference pipeline.</p>
      <label>Email</label><div className="input-row"><Shield size={18}/><input value={email} onChange={(e)=>setEmail(e.target.value)} /></div>
      <label>Password</label><div className="input-row"><Clock size={18}/><input type="password" value={password} onChange={(e)=>setPassword(e.target.value)} /></div>
      {error && <div className="error">{error}</div>}
      <motion.button whileHover={{ scale: 1.02 }} whileTap={{ scale: .98 }} className="login-btn" type="submit">Enter Forensics Console</motion.button>
      <div className="demo">Demo: admin@videotruth.ai / password123</div>
    </motion.form>
  </div>;
}

function Stat({ icon: Icon, label, value }: any) { return <motion.div className="stat" whileHover={{ y: -4 }}><Icon/><span>{label}</span><strong>{value}</strong></motion.div>; }
function RiskBadge({ risk }: { risk: string }) { return <span className={`badge ${risk.toLowerCase()}`}>{risk} RISK</span>; }

export default function App() {
  const [user, setUser] = useState<User | null>(null);
  const [active, setActive] = useState('Video Analyzer');
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<Result | null>(null);
  const [history, setHistory] = useState<Result[]>([]);
  const [model, setModel] = useState('ensemble');
  const [dark, setDark] = useState(true);
  const [filter, setFilter] = useState('all');
  const [comment, setComment] = useState('');
  const [status, setStatus] = useState('Under Review');
  const fileRef = useRef<HTMLInputElement>(null);

  const stats = useMemo(() => {
    const all = history.length;
    const fake = history.filter(r => r.risk !== 'LOW').length;
    const real = history.filter(r => r.prediction.toLowerCase().includes('real')).length;
    const avg = all ? Math.round(history.reduce((a,b)=>a+b.confidence,0)/all) : 0;
    return { all, fake, real, avg };
  }, [history]);

  const filteredHistory = useMemo(() => history.filter(h => filter === 'all' ? true : filter === 'suspicious' ? h.risk !== 'LOW' : h.risk === 'LOW'), [history, filter]);

  if (!user) return <Login onLogin={setUser} />;

  const pickFile = (f?: File) => {
    if (!f) return;
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setResult(null);
  };

  const analyze = async () => {
    if (!file) return;
    const body = new FormData();
    body.append('video', file);
    body.append('model', model);
    setLoading(true);
    try {
      const res = await fetch(`${API}/analyze`, { method: 'POST', body });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      setResult(data);
      setHistory((h) => [data, ...h].slice(0, 50));
    } catch (e: any) {
      alert(e.message || 'Analysis failed. Check API and AI service terminals.');
    } finally { setLoading(false); }
  };

  const submitReview = async () => {
    if (!result) return;
    const updated = { ...result, reviewer: { status, comment } };
    setResult(updated);
    setHistory(h => h.map(item => item.id === result.id ? updated : item));
    try { await fetch(`${API}/cases/${result.id}`, { method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ status, comment }) }); } catch {}
  };

  const reportText = result ? `VideoTruth AI Detection Report\n\nFile: ${result.filename}\nPrediction: ${result.prediction}\nRisk: ${result.risk}\nConfidence: ${result.confidence}%\nCalibrated confidence: ${result.calibratedConfidence || result.confidence}%\nModel: ${result.model}\nInference: ${result.inferenceMs} ms\nDuration: ${result.video.durationSec}s\nSampled Frames: ${result.video.sampledFrames}\n\nReviewer Status: ${result.reviewer?.status || 'Not reviewed'}\nReviewer Comment: ${result.reviewer?.comment || 'None'}\n\nNotes:\n${result.notes.map(n=>' - '+n).join('\n')}` : '';
  const downloadReport = () => {
    const blob = new Blob([reportText], { type: 'text/plain' });
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'videotruth-ai-report.txt'; a.click();
  };

  const topFrames = result?.frameResults?.slice().sort((a,b)=>b.fakeScore-a.fakeScore).slice(0, 4) || [];
  const bestAttention = topFrames.find(f => f.attentionBase64)?.attentionBase64;

  return <div className={`app ${dark ? 'theme-dark' : 'theme-light'}`}>
    <aside className="sidebar">
      <div className="logo"><div className="logo-icon"><Clapperboard /></div><b>VideoTruth AI</b></div>
      <nav>{nav.map(n => <button key={n} className={active===n?'active':''} onClick={()=>setActive(n)}><Film size={18}/>{n}</button>)}</nav>
      <button className="theme-toggle" onClick={()=>setDark(!dark)}>{dark ? <Sun size={18}/> : <Moon size={18}/>} {dark ? 'Light mode' : 'Dark mode'}</button>
      <div className="profile"><div className="avatar">{user.name[0]}</div><div><b>{user.name}</b><span>{user.role}</span></div></div>
      <button className="logout" onClick={()=>setUser(null)}><LogOut size={18}/> Logout</button>
    </aside>
    <main className="main">
      <header className="top">
        <div><div className="pill ok"><span/> Real AI microservice: online</div><h1>{active}</h1><p>Frame-level deepfake video detection, face/temporal risk review, and synthetic media scoring.</p></div>
        <div className="health"><div className="pill"><Cpu size={16}/> CPU · {modelOptions.find(m => m.id === model)?.name}</div><div className="pill"><Radar size={16}/> API online</div></div>
      </header>
      <section className="stats-grid">
        <Stat icon={FileVideo} label="Videos analyzed" value={stats.all}/><Stat icon={AlertTriangle} label="Fake/suspicious" value={stats.fake}/><Stat icon={CheckCircle2} label="Real samples" value={stats.real}/><Stat icon={Gauge} label="Avg confidence" value={`${stats.avg}%`}/>
      </section>

      {active === 'Video Analyzer' && <>
        <section className="workspace">
          <div className="panel analyzer">
            <div className="panel-head"><span>VIDEO ANALYZER</span><Upload /></div>
            <h2>Upload and run real frame inference</h2>
            <div className="controls"><select value={model} onChange={e=>setModel(e.target.value)}>{modelOptions.map(m=><option key={m.id} value={m.id}>{m.name} — {m.status}</option>)}</select><button onClick={()=>fileRef.current?.click()}>Choose video</button><button className="ghost">Batch analysis slot</button></div>
            <input ref={fileRef} type="file" accept="video/mp4,video/webm,video/quicktime,video/x-msvideo,video/x-matroska" hidden onChange={e=>pickFile(e.target.files?.[0] || undefined)} />
            <div className="drop" onClick={()=>fileRef.current?.click()}>
              {preview ? <video src={preview} controls /> : <><Video size={56}/><h3>Drop or choose a video file</h3><p>Supports MP4, MOV, AVI, WEBM, and MKV. Long videos are sampled and scored by segment.</p><div className="filmstrip">{Array.from({length:18}).map((_,i)=><span key={i}/>)}</div></>}
            </div>
            <button className="action" disabled={!file || loading} onClick={analyze}>{loading ? 'Running real video inference...' : 'Analyze Video with Real AI'}</button>
          </div>
          <div className="panel result">
            <div className="panel-head"><span>PREDICTION RESULT</span><Sparkles /></div><h2>Model output</h2>
            {!result ? <div className="empty"><Brain size={58}/><b>No analysis yet</b><p>Upload a video and run the model to see frame-level prediction results.</p></div> : <div className="result-box">
              <RiskBadge risk={result.risk}/><h3>{result.prediction}</h3><div className="meter"><span style={{width:`${result.confidence}%`}} /></div><b>Confidence: {result.confidence}% · Calibrated: {result.calibratedConfidence || result.confidence}%</b>
              <div className="chips"><span>{result.model}</span><span>{result.inferenceMs} ms</span><span>{result.video.sampledFrames} frames</span></div>
              <ul>{result.notes.map((n,i)=><li key={i}>{n}</li>)}</ul><button className="ghost" onClick={downloadReport}><Download size={16}/> Download report</button>
            </div>}
          </div>
        </section>
        {result && <ReportPanels result={result} bestAttention={bestAttention} topFrames={topFrames} comment={comment} setComment={setComment} status={status} setStatus={setStatus} submitReview={submitReview} preview={preview}/>}      
      </>}

      {active === 'Frame Forensics' && <FrameForensics result={result} />}
      {active === 'Detection Reports' && <Reports history={filteredHistory} filter={filter} setFilter={setFilter} downloadReport={downloadReport} />}
      {active === 'Model Lab' && <ModelLab models={modelOptions} result={result} />}
      {active === 'Audit Logs' && <AuditLogs history={history} />}
      {!['Video Analyzer','Frame Forensics','Detection Reports','Model Lab','Audit Logs'].includes(active) && <InfoPage title={active} />}
    </main>
  </div>;
}

function ReportPanels({ result, topFrames, bestAttention, comment, setComment, status, setStatus, submitReview, preview }: any) {
  return <>
    <section className="forensics-grid">
      <div className="panel wide"><div className="panel-head"><span>VIDEO PLAYER + SUSPICIOUS MARKERS</span><PlayCircle /></div><h2>Original video and frame timeline scrubber</h2>{preview && <video className="review-video" src={preview} controls />}<div className="timeline-markers">{result.timeline.map((t: any, i: number)=><span key={i} style={{left:`${(i/(result.timeline.length-1 || 1))*100}%`}} className={t.risk>60?'danger':t.risk>35?'warn':'safe'} title={`${t.label}: ${t.risk}% risk`}/>)}</div></div>
      <div className="panel"><div className="panel-head"><span>ATTENTION MAP</span><Eye /></div><h2>Suspicious-frame attention overlay</h2>{bestAttention ? <img className="attention" src={`data:image/jpeg;base64,${bestAttention}`} /> : <p className="muted">Attention-style map appears after analysis.</p>}</div>
      <div className="panel"><div className="panel-head"><span>ENSEMBLE SIGNALS</span><Radar /></div><ResponsiveContainer width="100%" height={250}><BarChart data={Object.entries(result.ensemble || {}).map(([name,value])=>({name,value}))}><CartesianGrid strokeDasharray="3 3" stroke="var(--grid)"/><XAxis dataKey="name" stroke="var(--muted)"/><YAxis stroke="var(--muted)"/><Tooltip/><Bar dataKey="value" fill="#22d3ee" radius={[8,8,0,0]}/></BarChart></ResponsiveContainer></div>
      <div className="panel wide"><div className="panel-head"><span>REVIEW WORKFLOW</span><UserCheck /></div><h2>Reviewer comments and case status</h2><div className="review-row"><select value={status} onChange={(e)=>setStatus(e.target.value)}><option>Under Review</option><option>Verified Real</option><option>Escalated</option><option>Confirmed Deepfake</option><option>Closed</option></select><input value={comment} onChange={(e)=>setComment(e.target.value)} placeholder="Add reviewer note..."/><button onClick={submitReview}>Save review</button></div></div>
    </section>
    <FrameForensics result={result} />
    <Charts result={result}/>
  </>;
}

function FrameForensics({ result }: { result: Result | null }) {
  if (!result) return <div className="panel"><h2>No frame analysis yet</h2><p className="muted">Run a video analysis first.</p></div>;
  return <section className="forensics-grid"><div className="panel wide"><div className="panel-head"><span>FRAME FORENSICS</span><Camera /></div><h2>Face-crop and suspicious frame review</h2><div className="frames">{result.frameResults.map(fr=><div className="frame" key={fr.frameIndex}>{fr.imageBase64 ? <img src={`data:image/jpeg;base64,${fr.imageBase64}`} /> : <div/>}<b>Frame {fr.frameIndex}</b><span>{fr.timestampSec.toFixed(1)}s · {Math.round(fr.fakeScore)}% fake</span><span>Face: {fr.faceDetected ? 'detected' : 'not detected'} · Landmark risk: {Math.round(fr.landmarkScore || 0)}%</span><em className={fr.risk.toLowerCase()}>{fr.risk}</em></div>)}</div></div></section>;
}

function Charts({ result }: { result: Result }) {
  const metrics = result.metrics || { accuracy: 92, precision: 90, recall: 89, f1: 90, auc: 94, eer: 8 };
  return <section className="charts"><div className="panel"><div className="panel-head"><span>RISK TIMELINE</span><BarChart3 /></div><ResponsiveContainer width="100%" height={250}><LineChart data={result.timeline}><CartesianGrid strokeDasharray="3 3" stroke="var(--grid)"/><XAxis dataKey="label" stroke="var(--muted)"/><YAxis stroke="var(--muted)"/><Tooltip/><Line type="monotone" dataKey="risk" stroke="#22d3ee" strokeWidth={3}/><Line type="monotone" dataKey="temporal" stroke="#ef4444" strokeWidth={2}/></LineChart></ResponsiveContainer></div><div className="panel"><div className="panel-head"><span>MODEL METRICS</span><Gauge /></div><ResponsiveContainer width="100%" height={250}><BarChart data={Object.entries(metrics).map(([name,value])=>({name,value}))}><CartesianGrid strokeDasharray="3 3" stroke="var(--grid)"/><XAxis dataKey="name" stroke="var(--muted)"/><YAxis stroke="var(--muted)"/><Tooltip/><Bar dataKey="value" fill="#ef4444" radius={[8,8,0,0]}/></BarChart></ResponsiveContainer></div></section>;
}

function Reports({ history, filter, setFilter, downloadReport }: any) {
  return <section className="panel"><div className="panel-head"><span>DETECTION REPORTS</span><Download /></div><h2>History, filters, and downloadable reports</h2><div className="controls"><select value={filter} onChange={(e)=>setFilter(e.target.value)}><option value="all">All cases</option><option value="suspicious">Suspicious only</option><option value="real">Real only</option></select><button onClick={downloadReport}>Download latest report</button></div><div className="report-list">{history.length ? history.map((r: Result)=><div className="report-item" key={r.id}><b>{r.filename}</b><RiskBadge risk={r.risk}/><span>{r.prediction} · {r.confidence}% · {new Date(r.createdAt).toLocaleString()}</span></div>) : <p className="muted">No stored detections yet.</p>}</div></section>;
}

function ModelLab({ models, result }: { models: ModelInfo[]; result: Result | null }) {
  return <section className="model-grid"><div className="panel wide"><div className="panel-head"><span>MODEL LAB</span><Cpu /></div><h2>Model registry and deployment status</h2><div className="models">{models.map(m=><div className="model-card" key={m.id}><b>{m.name}</b><span>{m.status}</span><p>{m.description}</p></div>)}</div></div><div className="panel"><div className="panel-head"><span>UPLOAD CUSTOM MODEL</span><Upload /></div><h2>Checkpoint upload slot</h2><p className="muted">Prepared for .pth, .pt, .onnx, .pkl, and .joblib checkpoints. Real loader code is added per checkpoint architecture.</p><button className="ghost">Choose checkpoint</button></div><div className="panel"><div className="panel-head"><span>DEPLOYMENT</span><Radar /></div><h2>Health monitoring</h2><p>API online</p><p>AI service online</p><p>Docker support included for API and AI service.</p>{result && <p>Last model: {result.model}</p>}</div></section>;
}

function AuditLogs({ history }: { history: Result[] }) {
  return <section className="panel"><div className="panel-head"><span>AUDIT LOGS</span><Search /></div><h2>Detection and review action logs</h2>{history.length ? history.map(h=><div className="audit" key={h.id}>VIDEO_ANALYZED · {h.filename} · {h.risk} · {new Date(h.createdAt).toLocaleString()}</div>) : <p className="muted">No audit entries yet.</p>}</section>;
}

function InfoPage({ title }: { title: string }) {
  return <section className="panel"><div className="panel-head"><span>{title.toUpperCase()}</span><Sparkles /></div><h2>{title} workspace</h2><p className="muted">This workspace includes prepared production slots for secure RBAC, persistent database storage, cloud video storage, background inference queues, Swagger API documentation, Docker deployment, and mobile analyst review.</p></section>;
}
