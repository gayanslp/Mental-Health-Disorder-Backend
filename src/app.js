import express from 'express';
import healthRoutes from './routes/healthRoutes.js';

const app = express();

// Parse JSON request bodies
app.use(express.json());

// API Routes
app.use('/api', healthRoutes);

// Root route
app.get('/', (req, res) => {
  res.status(200).json({
    project: 'Student Depression Prediction System',
    component: 'Express Backend API',
    status: 'active',
    healthCheck: '/api/health'
  });
});

export default app;
