import express from 'express';
import cors from 'cors';
import multer from 'multer';
import fs from 'fs';
import path from 'path';
import FormData from 'form-data';
import { createServer } from 'http';
import { Server } from 'socket.io';

const PORT = Number(process.env.PORT || 5000);
const AI_URL = process.env.AI_SERVICE_URL || 'http://localhost:8000';
const root = process.cwd();
const uploadDir = path.join(root, 'uploads');
const dataDir = path.join(root, 'data');
const modelDir = path.join(root, 'models');
fs.mkdirSync(uploadDir, { recursive: true });
fs.mkdirSync(dataDir, { recursive: true });
fs.mkdirSync(modelDir, { recursive: true });

const app = express();
const httpServer = createServer(app);
const io = new Server(httpServer, { cors: { origin: '*' } });
app.use(cors());
app.use(express.json({ limit: '4mb' }));

const rateMap = new Map<string, { count: number; reset: number }>();
function rateLimit(req: express.Request, res: express.Response, next: express.NextFunction) {
  const key = req.ip || 'local';
  const now = Date.now();
  const entry = rateMap.get(key) || { count: 0, reset: now + 60_000 };
  if (now > entry.reset) { entry.count = 0; entry.reset = now + 60_000; }
  entry.count += 1;
  rateMap.set(key, entry);
  if (entry.count > 12) return res.status(429).json({ message: 'Upload rate limit exceeded. Try again later.' });
  next();
}

const storage = multer.diskStorage({
  destination: uploadDir,
  filename: (_req, file, cb) => cb(null, `${Date.now()}-${file.originalname.replace(/[^a-zA-Z0-9._-]/g, '_')}`)
});

const upload = multer({
  storage,
  limits: { fileSize: 500 * 1024 * 1024 },
  fileFilter: (_req, file, cb) => {
    const allowed = ['video/mp4', 'video/webm', 'video/quicktime', 'video/x-msvideo', 'video/x-matroska'];
    const extAllowed = /\.(mp4|mov|avi|webm|mkv)$/i.test(file.originalname);
    if (!allowed.includes(file.mimetype) && !extAllowed) return cb(new Error('Unsupported video type. Use MP4, MOV, AVI, WEBM, or MKV.'));
    cb(null, true);
  }
});

const modelUpload = multer({
  storage: multer.diskStorage({ destination: modelDir, filename: (_req, file, cb) => cb(null, `${Date.now()}-${file.originalname.replace(/[^a-zA-Z0-9._-]/g, '_')}`) }),
  limits: { fileSize: 1024 * 1024 * 1024 },
  fileFilter: (_req, file, cb) => {
    if (!/\.(pth|pt|onnx|pkl|joblib)$/i.test(file.originalname)) return cb(new Error('Only .pth, .pt, .onnx, .pkl, or .joblib model files are accepted.'));
    cb(null, true);
  }
});

const readJson = (name: string) => {
  const p = path.join(dataDir, name);
  if (!fs.existsSync(p)) return [];
  try { return JSON.parse(fs.readFileSync(p, 'utf-8')); } catch { return []; }
};
const writeJson = (name: string, data: any) => fs.writeFileSync(path.join(dataDir, name), JSON.stringify(data, null, 2));
const audit = (entry: any) => {
  const audits = readJson('audit.json');
  audits.unshift({ time: new Date().toISOString(), ...entry });
  writeJson('audit.json', audits.slice(0, 500));
};

app.get('/api/health', async (_req, res) => {
  let ai: any = { status: 'offline' };
  try { ai = await fetch(`${AI_URL}/health`).then(r => r.json()); } catch {}
  res.json({ status: 'ok', api: 'online', aiService: ai, aiServiceUrl: AI_URL, queue: 'inline-demo', storage: 'local-json', docker: 'ready' });
});

app.get('/api/models', async (_req, res) => {
  let aiModels: any = [];
  try { aiModels = await fetch(`${AI_URL}/models`).then(r => r.json()); } catch {}
  res.json({ models: aiModels.models || [], customModels: fs.readdirSync(modelDir).filter(f => /\.(pth|pt|onnx|pkl|joblib)$/i.test(f)) });
});

app.get('/api/history', (_req, res) => res.json(readJson('history.json')));
app.get('/api/audit', (_req, res) => res.json(readJson('audit.json')));

app.post('/api/analyze', rateLimit, upload.single('video'), async (req, res) => {
  if (!req.file) return res.status(400).json({ message: 'No video file uploaded.' });
  const started = Date.now();
  try {
    const maxDuration = Number(req.body.maxDuration || 180);
    const form = new FormData();
    form.append('file', fs.createReadStream(req.file.path), { filename: req.file.originalname, contentType: req.file.mimetype });
    form.append('model', String(req.body.model || 'ensemble'));
    form.append('maxDuration', String(maxDuration));
    const aiResp = await fetch(`${AI_URL}/predict-video`, { method: 'POST', body: form as any, headers: form.getHeaders() as any });
    if (!aiResp.ok) throw new Error(await aiResp.text());
    const ai = await aiResp.json();
    const result = { id: `VT-${Date.now()}`, filename: req.file.originalname, createdAt: new Date().toISOString(), inferenceMs: Date.now() - started, reviewer: { status: 'New', comment: '' }, ...ai };
    const history = readJson('history.json');
    history.unshift(result);
    writeJson('history.json', history.slice(0, 200));
    audit({ action: 'VIDEO_ANALYZED', file: req.file.originalname, result: result.prediction, risk: result.risk, model: req.body.model || 'ensemble' });
    io.emit('video:analyzed', result);
    res.json(result);
  } catch (err: any) {
    audit({ action: 'VIDEO_ANALYSIS_FAILED', file: req.file.originalname, error: err.message });
    res.status(500).json({ message: err.message || 'AI analysis failed.' });
  } finally {
    setTimeout(() => req.file && fs.existsSync(req.file.path) && fs.unlinkSync(req.file.path), 1000 * 60 * 5);
  }
});

app.post('/api/batch-analyze', rateLimit, upload.array('videos', 6), async (req, res) => {
  const files = (req.files || []) as Express.Multer.File[];
  audit({ action: 'BATCH_ANALYSIS_REQUESTED', count: files.length });
  res.json({ message: 'Batch analysis endpoint ready.', count: files.length, mode: 'prototype', note: 'Production version should push each file to a background queue.' });
});

app.patch('/api/cases/:id', (req, res) => {
  const history = readJson('history.json');
  const idx = history.findIndex((h: any) => h.id === req.params.id);
  if (idx === -1) return res.status(404).json({ message: 'Case not found in local history.' });
  history[idx].reviewer = { status: req.body.status || 'Under Review', comment: req.body.comment || '' };
  writeJson('history.json', history);
  audit({ action: 'CASE_REVIEW_UPDATED', caseId: req.params.id, status: history[idx].reviewer.status });
  io.emit('case:updated', history[idx]);
  res.json(history[idx]);
});

app.post('/api/custom-models', modelUpload.single('model'), (req, res) => {
  if (!req.file) return res.status(400).json({ message: 'No model checkpoint uploaded.' });
  audit({ action: 'CUSTOM_MODEL_UPLOADED', file: req.file.originalname });
  res.json({ message: 'Custom model uploaded. Add loader code for this architecture before inference.', file: req.file.filename, supported: ['.pth', '.pt', '.onnx', '.pkl', '.joblib'] });
});

app.get('/api/docs', (_req, res) => res.json({
  openapi: '3.0-prototype',
  title: 'VideoTruth Real AI API',
  endpoints: [
    { method: 'GET', path: '/api/health', description: 'API and AI service health plus deployment status' },
    { method: 'GET', path: '/api/models', description: 'Model registry and custom model list' },
    { method: 'POST', path: '/api/analyze', description: 'Upload a video and run frame/face/temporal/audio-video inference' },
    { method: 'POST', path: '/api/batch-analyze', description: 'Prototype batch video analysis endpoint' },
    { method: 'PATCH', path: '/api/cases/:id', description: 'Update reviewer status and comment' },
    { method: 'POST', path: '/api/custom-models', description: 'Upload .pth/.pt/.onnx/.pkl/.joblib checkpoint' },
    { method: 'GET', path: '/api/history', description: 'Persistent local JSON detection history' },
    { method: 'GET', path: '/api/audit', description: 'Persistent local JSON audit logs' }
  ],
  productionNotes: ['Replace local JSON with MongoDB/PostgreSQL', 'Add password hashing, refresh tokens, and RBAC', 'Move heavy inference to a queue worker', 'Use object storage for videos and extracted frames']
}));

io.on('connection', socket => socket.emit('system:ready', { message: 'VideoTruth realtime channel online' }));

httpServer.listen(PORT, () => {
  console.log(`VideoTruth API running on http://localhost:${PORT}`);
  console.log(`AI service expected at ${AI_URL}`);
});
