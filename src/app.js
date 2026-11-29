import express from 'express';
import cors from 'cors';
import healthRoutes from './routes/healthRoutes.js';
import predictionRoutes from './routes/predictionRoutes.js';

const app = express();

// Middleware
app.use(cors());
app.use(express.json());

// API Routes
app.use('/api', healthRoutes);
app.use('/api', predictionRoutes);

// Root informative route
app.get('/', (req, res) => {
  res.status(200).json({
    project: 'Student Depression Prediction System',
    component: 'Express Backend API Gateway',
    status: 'active',
    endpoints: {
      health: 'GET /api/health',
      predict: 'POST /api/predict'
    }
  });
});

export default app;
