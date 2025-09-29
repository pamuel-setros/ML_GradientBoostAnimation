// Gradient Boosting Demo - main.js
// Generates noisy cubic data and fits a simple gradient boosting regressor (stumps)

const canvas = document.getElementById('gb-canvas');
const ctx = canvas.getContext('2d');
const WIDTH = canvas.width;
const HEIGHT = canvas.height;

// Generate noisy cubic data
function generateData(n = 120) {
    const points = [];
    for (let i = 0; i < n; i++) {
        const x = Math.random() * 2 - 1; // [-1, 1]
        const y = 1.5 * x ** 3 - 0.5 * x + 0.2 + (Math.random() - 0.5) * 0.3;
        points.push({ x, y });
    }
    return points;
}

const data = generateData();

// Map data to canvas coordinates
function toCanvas({ x, y }) {
    return {
        cx: (x + 1) * WIDTH / 2,
        cy: HEIGHT - ((y + 1) * HEIGHT / 2)
    };
}

// Draw points
function drawPoints(points) {
    ctx.clearRect(0, 0, WIDTH, HEIGHT);
    ctx.fillStyle = '#3498db';
    for (const pt of points) {
        const { cx, cy } = toCanvas(pt);
        ctx.beginPath();
        ctx.arc(cx, cy, 3, 0, 2 * Math.PI);
        ctx.fill();
    }
}

// Simple regression tree stump (1 split)
function fitStump(X, y, regions = 10) {
    // Try splits at evenly spaced x
    let bestSplit = null;
    let bestMSE = Infinity;
    let bestLeft = 0, bestRight = 0;
    for (let r = 1; r < regions; r++) {
        const split = -1 + 2 * r / regions;
        let left = [], right = [];
        for (let i = 0; i < X.length; i++) {
            if (X[i] < split) left.push(y[i]);
            else right.push(y[i]);
        }
        if (left.length === 0 || right.length === 0) continue;
        const leftMean = left.reduce((a, b) => a + b, 0) / left.length;
        const rightMean = right.reduce((a, b) => a + b, 0) / right.length;
        let mse = 0;
        for (let i = 0; i < X.length; i++) {
            mse += ((X[i] < split ? leftMean : rightMean) - y[i]) ** 2;
        }
        if (mse < bestMSE) {
            bestMSE = mse;
            bestSplit = split;
            bestLeft = leftMean;
            bestRight = rightMean;
        }
    }
    return { split: bestSplit, left: bestLeft, right: bestRight };
}

// Gradient Boosting with stumps
function fitGradientBoosting(points, nTrees, learningRate) {
    const X = points.map(p => p.x);
    const y = points.map(p => p.y);
    let pred = new Array(X.length).fill(0);
    const stumps = [];
    for (let t = 0; t < nTrees; t++) {
        const residual = y.map((yi, i) => yi - pred[i]);
        const stump = fitStump(X, residual);
        stumps.push(stump);
        for (let i = 0; i < X.length; i++) {
            pred[i] += learningRate * (X[i] < stump.split ? stump.left : stump.right);
        }
    }
    return stumps;
}

// Predict using stumps
function predictStumps(stumps, learningRate, x) {
    let y = 0;
    for (const stump of stumps) {
        y += learningRate * (x < stump.split ? stump.left : stump.right);
    }
    return y;
}

// Draw fitted line
function drawLine(stumps, learningRate) {
    ctx.save();
    ctx.strokeStyle = '#e74c3c';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    for (let px = 0; px <= WIDTH; px += 2) {
        const x = px / WIDTH * 2 - 1;
        const y = predictStumps(stumps, learningRate, x);
        const { cx, cy } = toCanvas({ x, y });
        if (px === 0) ctx.moveTo(cx, cy);
        else ctx.lineTo(cx, cy);
    }
    ctx.stroke();
    ctx.restore();
}

// UI controls
const numTreesSlider = document.getElementById('num-trees');
const numTreesValue = document.getElementById('num-trees-value');
const learningRateSelect = document.getElementById('learning-rate');

function update() {
    const nTrees = parseInt(numTreesSlider.value);
    const lr = parseFloat(learningRateSelect.value);
    numTreesValue.textContent = nTrees;
    drawPoints(data);
    const stumps = fitGradientBoosting(data, nTrees, lr);
    drawLine(stumps, lr);
}

numTreesSlider.addEventListener('input', update);
learningRateSelect.addEventListener('change', update);

// Initial draw
update();
