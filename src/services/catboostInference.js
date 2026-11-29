import modelData from '../catboost_model.json' with { type: 'json' };

// Categories learned by scikit-learn OneHotEncoder (in exact column order)
const CATEGORIES = {
  Gender: ['Female', 'Male'],
  Family_background: ['Lower Middle class', 'Middle class', 'Rich class'],
  Relationship_status: ['Complicated', 'In a Relationship', 'Single'],
  Marital_status: ['Married', 'Separated', 'Unmarried'],
  Living_style: ['Bachelor', 'Family'],
  friend_circle: ['No', 'Yes'],
  Home_division: ['Barisal', 'Chittagong', 'Dhaka', 'Khulna', 'Mymensingh', 'Rajshahi', 'Rangpur', 'Sylhet']
};

/**
 * Transforms 11 input features into 27 float features matching the pipeline preprocessor
 */
export function preprocessFeatures(input) {
  const floats = [];

  // Numerical features (passthrough): Age, Current_semester, CGPA, Cost_without_study
  floats.push(Number(input.Age) || 0);
  floats.push(Number(input.Current_semester) || 0);
  floats.push(Number(input.CGPA) || 0);
  floats.push(Number(input.Cost_without_study) || 0);

  // Categorical features (OneHotEncoder with handle_unknown='ignore')
  const catFields = [
    'Gender',
    'Family_background',
    'Relationship_status',
    'Marital_status',
    'Living_style',
    'friend_circle',
    'Home_division'
  ];

  for (const field of catFields) {
    const categories = CATEGORIES[field];
    const val = String(input[field] ?? '').trim();
    for (const cat of categories) {
      floats.push(val.toLowerCase() === cat.toLowerCase() ? 1.0 : 0.0);
    }
  }

  return floats;
}

/**
 * Evaluates the trained CatBoost decision trees
 */
export function predictCatboost(floatFeatures) {
  const {
    float_feature_borders,
    float_features_index,
    tree_count,
    tree_depth,
    tree_split_border,
    tree_split_feature_index,
    tree_split_xor_mask,
    leaf_values,
    scale,
    biases
  } = modelData;

  // Binarize float features against borders
  const binaryFeatures = new Array(27).fill(0);
  for (let i = 0; i < 27; i++) {
    const borders = float_feature_borders[i];
    const featVal = floatFeatures[float_features_index[i]];
    let count = 0;
    for (let b = 0; b < borders.length; b++) {
      if (featVal > borders[b]) {
        count++;
      }
    }
    binaryFeatures[i] = count;
  }

  // Evaluate trees
  let rawSum = 0.0;
  let treeSplitsIndex = 0;
  let currentTreeLeafValuesIndex = 0;

  for (let treeId = 0; treeId < tree_count; treeId++) {
    const currentDepth = tree_depth[treeId];
    let index = 0;
    for (let depth = 0; depth < currentDepth; depth++) {
      const borderVal = tree_split_border[treeSplitsIndex + depth];
      const featureIdx = tree_split_feature_index[treeSplitsIndex + depth];
      const xorMask = tree_split_xor_mask[treeSplitsIndex + depth];
      const bit = ((binaryFeatures[featureIdx] ^ xorMask) >= borderVal) ? 1 : 0;
      index |= (bit << depth);
    }

    rawSum += leaf_values[currentTreeLeafValuesIndex + index][0];
    treeSplitsIndex += currentDepth;
    currentTreeLeafValuesIndex += (1 << currentDepth);
  }

  const rawOutput = scale * rawSum + biases[0];

  // Logistic sigmoid
  const probDepressed = 1.0 / (1.0 + Math.exp(-rawOutput));
  const probNotDepressed = 1.0 - probDepressed;

  const prediction = probDepressed >= 0.5 ? 1 : 0;
  const result = prediction === 1 ? 'Yes' : 'No';
  const roundedProbability = Number(probDepressed.toFixed(4));

  return {
    rawOutput,
    prediction,
    result,
    probability: roundedProbability,
    probabilities: [Number((1 - roundedProbability).toFixed(4)), roundedProbability],
    message: `Depression prediction: ${result}`
  };
}
