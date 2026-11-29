import express from 'express';
import { predictDepression } from '../controllers/predictionController.js';

const router = express.Router();

/**
 * @route   POST /api/predict
 * @desc    Predict student depression risk using the CatBoost ML pipeline
 * @access  Public
 */
router.post('/predict', predictDepression);

export default router;
