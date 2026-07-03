const fs = require('fs');

function sigmoid(z){ return 1 / (1 + Math.exp(-z)); }

function predict(features, coefficients, intercept, row){
  let z = intercept;
  features.forEach((f, i) => { z += coefficients[i] * row[i]; });
  return sigmoid(z);
}

const models = JSON.parse(fs.readFileSync('models/calculator_models.json', 'utf8'));
const testCases = JSON.parse(fs.readFileSync('node_calc_test.json', 'utf8'));

console.log('Validating the calculator\'s JS sigmoid(w.x+b) logic against real sklearn predictions:\n');
let overallMaxDiff = 0;

for (const key of Object.keys(testCases)){
  const m = models[key];
  const tc = testCases[key];
  console.log(`=== ${key} ===`);
  let maxDiff = 0;
  tc.rows.forEach((row, i) => {
    const jsProb = predict(m.features, m.coefficients, m.intercept, row);
    const expected = tc.expected_proba[i];
    const diff = Math.abs(jsProb - expected);
    maxDiff = Math.max(maxDiff, diff);
    console.log(`  Row ${i}: JS=${jsProb.toFixed(6)}  Python=${expected.toFixed(6)}  diff=${diff.toExponential(2)}`);
  });
  console.log(`  Max diff: ${maxDiff.toExponential(2)} — ${maxDiff < 1e-6 ? 'PASS' : 'MISMATCH'}\n`);
  overallMaxDiff = Math.max(overallMaxDiff, maxDiff);
}

console.log(`Overall: ${overallMaxDiff < 1e-6 ? 'ALL PASS' : 'SOME FAILED'}`);
