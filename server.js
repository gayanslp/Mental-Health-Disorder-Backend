import dotenv from 'dotenv';
dotenv.config();

import app from './src/app.js';

const PORT = process.env.PORT || 5000;
const ML_URL = process.env.ML_SERVICE_URL || 'http://127.0.0.1:8000';

app.listen(PORT, () => {
  console.log(`[Backend] Server listening on http://localhost:${PORT}`);
  console.log(`[Backend] ML Service configured at: ${ML_URL}`);
  console.log(`[Backend] Health check: http://localhost:${PORT}/api/health`);
  console.log(`[Backend] Predict route: POST http://localhost:${PORT}/api/predict`);
});
