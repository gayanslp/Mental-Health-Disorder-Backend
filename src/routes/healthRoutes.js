import express from 'express';

const router = express.Router();

/**
 * @route   GET /api/health
 * @desc    Basic health check endpoint to verify backend server availability
 * @access  Public
 */
router.get('/health', (req, res) => {
  res.status(200).json({
    status: 'ok',
    service: 'student-depression-prediction-backend',
    message: 'Backend server is running smoothly',
    timestamp: new Date().toISOString()
  });
});

export default router;
