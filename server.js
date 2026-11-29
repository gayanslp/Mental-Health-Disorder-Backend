import app from './src/app.js';

const PORT = process.env.PORT || 5000;

app.listen(PORT, () => {
  console.log(`[Backend] Server listening on http://localhost:${PORT}`);
  console.log(`[Backend] Health check available at: http://localhost:${PORT}/api/health`);
});
