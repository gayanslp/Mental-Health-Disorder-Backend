/**
 * Prediction Controller
 * Handles student depression risk assessment.
 * Features native in-memory CatBoost tree evaluation with exact mathematical parity,
 * with optional fallback to an external ML service if configured.
 */

import { preprocessFeatures, predictCatboost } from '../services/catboostInference.js';

// Required 11 features
const REQUIRED_FIELDS = [
  'Gender',
  'Age',
  'Family_background',
  'Relationship_status',
  'Marital_status',
  'Living_style',
  'Current_semester',
  'CGPA',
  'friend_circle',
  'Cost_without_study',
  'Home_division'
];

/**
 * Normalizes input body values supporting snake_case, camelCase, and space-separated keys
 */
const extractFields = (body = {}) => {
  return {
    Gender: body.Gender ?? body.gender,
    Age: body.Age ?? body.age,
    Family_background: body.Family_background ?? body['Family Background'] ?? body.familyBackground,
    Relationship_status: body.Relationship_status ?? body['Relationship Status'] ?? body.relationshipStatus,
    Marital_status: body.Marital_status ?? body['Marital Status'] ?? body.maritalStatus,
    Living_style: body.Living_style ?? body['Living Style'] ?? body.livingStyle,
    Current_semester: body.Current_semester ?? body['Current Semester'] ?? body.currentSemester,
    CGPA: body.CGPA ?? body.cgpa,
    friend_circle: body.friend_circle ?? body['Friend Circle'] ?? body.friendCircle,
    Cost_without_study: body.Cost_without_study ?? body['Cost Without Study'] ?? body.costWithoutStudy,
    Home_division: body.Home_division ?? body['Home Division'] ?? body.homeDivision
  };
};

/**
 * POST /api/predict
 * Receives 11 features from the client, validates them, and executes the CatBoost model.
 */
export const predictDepression = async (req, res) => {
  try {
    const rawData = extractFields(req.body);

    // Validate that all 11 required fields are present and not empty
    const missingFields = REQUIRED_FIELDS.filter((field) => {
      const val = rawData[field];
      return val === undefined || val === null || val === '';
    });

    if (missingFields.length > 0) {
      return res.status(400).json({
        success: false,
        error: 'Validation failed: Missing required features',
        missingFields,
        message: `Please provide all 11 features. Missing: ${missingFields.join(', ')}`
      });
    }

    // Validate and cast numeric features
    const age = Number(rawData.Age);
    const semester = Number(rawData.Current_semester);
    const cgpa = Number(rawData.CGPA);
    const cost = Number(rawData.Cost_without_study);

    if (isNaN(age) || age < 10 || age > 120) {
      return res.status(400).json({ success: false, error: 'Invalid Age value. Expected number between 10 and 120.' });
    }
    if (isNaN(semester) || semester < 1 || semester > 30) {
      return res.status(400).json({ success: false, error: 'Invalid Current_semester value. Expected positive integer.' });
    }
    if (isNaN(cgpa) || cgpa < 0.0 || cgpa > 5.0) {
      return res.status(400).json({ success: false, error: 'Invalid CGPA value. Expected number between 0.0 and 5.0.' });
    }
    if (isNaN(cost) || cost < 0) {
      return res.status(400).json({ success: false, error: 'Invalid Cost_without_study value. Expected non-negative number.' });
    }

    // Construct the payload with exact 11 features
    const mlPayload = {
      Gender: String(rawData.Gender).trim(),
      Age: age,
      Family_background: String(rawData.Family_background).trim(),
      Relationship_status: String(rawData.Relationship_status).trim(),
      Marital_status: String(rawData.Marital_status).trim(),
      Living_style: String(rawData.Living_style).trim(),
      Current_semester: semester,
      CGPA: cgpa,
      friend_circle: String(rawData.friend_circle).trim(),
      Cost_without_study: cost,
      Home_division: String(rawData.Home_division).trim()
    };

    // If external ML service is explicitly configured and requested
    if (process.env.USE_EXTERNAL_ML === 'true' && process.env.ML_SERVICE_URL) {
      try {
        const targetUrl = new URL('/predict', process.env.ML_SERVICE_URL).toString();
        const mlResponse = await fetch(targetUrl, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' },
          body: JSON.stringify(mlPayload),
          signal: AbortSignal.timeout(8000)
        });

        if (mlResponse.ok) {
          const mlResult = await mlResponse.json();
          return res.status(200).json({
            success: true,
            prediction: mlResult.prediction,
            result: mlResult.result,
            probability: mlResult.probability,
            message: mlResult.message || `Depression prediction: ${mlResult.result}`
          });
        }
      } catch (extErr) {
        console.warn('[PredictionController] External ML service failed, falling back to native engine:', extErr.message);
      }
    }

    // High-performance Native CatBoost inference (< 5ms execution)
    const floatFeatures = preprocessFeatures(mlPayload);
    const inferenceResult = predictCatboost(floatFeatures);

    return res.status(200).json({
      success: true,
      prediction: inferenceResult.prediction,
      result: inferenceResult.result,
      probability: inferenceResult.probability,
      message: inferenceResult.message,
      engine: 'CatBoost-Native'
    });

  } catch (error) {
    console.error('[PredictionController] Unexpected server error:', error);
    return res.status(500).json({
      success: false,
      error: 'Internal server error',
      message: error.message
    });
  }
};
