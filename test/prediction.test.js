import test from 'node:test';
import assert from 'node:assert/strict';
import app from '../src/app.js';
import http from 'node:http';

let server;
let baseUrl;

test.before(async () => {
  server = http.createServer(app);
  await new Promise((resolve) => server.listen(0, resolve));
  const port = server.address().port;
  baseUrl = `http://127.0.0.1:${port}`;
});

test.after(async () => {
  await new Promise((resolve) => server.close(resolve));
});

test('GET /api/health - returns 200 with ok status', async () => {
  const res = await fetch(`${baseUrl}/api/health`);
  assert.equal(res.status, 200);
  const data = await res.json();
  assert.equal(data.status, 'ok');
  assert.equal(data.service, 'student-depression-prediction-backend');
});

test('POST /api/predict - returns 400 when required features are missing', async () => {
  const res = await fetch(`${baseUrl}/api/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ Gender: 'Male', Age: 22 })
  });
  assert.equal(res.status, 400);
  const data = await res.json();
  assert.equal(data.success, false);
  assert.ok(data.missingFields.length > 0);
});

test('POST /api/predict - returns 400 when CGPA is out of bounds', async () => {
  const invalidBody = {
    Gender: 'Male',
    Age: 22,
    Family_background: 'Moderate',
    Relationship_status: 'Single',
    Marital_status: 'Unmarried',
    Living_style: 'With Family',
    Current_semester: 6,
    CGPA: 8.5, // Invalid > 5.0
    friend_circle: 'Average',
    Cost_without_study: 14000,
    Home_division: 'Dhaka'
  };

  const res = await fetch(`${baseUrl}/api/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(invalidBody)
  });
  assert.equal(res.status, 400);
  const data = await res.json();
  assert.equal(data.success, false);
});

test('POST /api/predict - returns 200 with exact CatBoost prediction', async () => {
  const sample = {
    Gender: 'Female',
    Age: 21,
    Family_background: 'Middle class',
    Relationship_status: 'Single',
    Marital_status: 'Unmarried',
    Living_style: 'Family',
    Current_semester: 4,
    CGPA: 3.45,
    friend_circle: 'Yes',
    Cost_without_study: 5000.0,
    Home_division: 'Dhaka'
  };

  const res = await fetch(`${baseUrl}/api/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(sample)
  });

  assert.equal(res.status, 200);
  const data = await res.json();
  assert.equal(data.success, true);
  assert.equal(data.prediction, 0);
  assert.equal(data.result, 'No');
  assert.equal(data.probability, 0.3749);
});
