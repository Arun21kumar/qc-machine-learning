// UI value sync
const samplesSlider = document.getElementById('samples');
const noiseSlider = document.getElementById('noise');
const factorSlider = document.getElementById('factor');
document.getElementById('samples_val').textContent = samplesSlider.value;
document.getElementById('noise_val').textContent = parseFloat(noiseSlider.value).toFixed(2);
document.getElementById('factor_val').textContent = parseFloat(factorSlider.value).toFixed(2);
samplesSlider.oninput = () => document.getElementById('samples_val').textContent = samplesSlider.value;
noiseSlider.oninput = () => document.getElementById('noise_val').textContent = parseFloat(noiseSlider.value).toFixed(2);
factorSlider.oninput = () => document.getElementById('factor_val').textContent = parseFloat(factorSlider.value).toFixed(2);

// Chart.js setup
let chart;
function renderChart(classical, quantum) {
    const ctx = document.getElementById('accuracy_chart').getContext('2d');
    if (chart) chart.destroy();
    chart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: classical.map(r => r.name).concat([quantum.name]),
            datasets: [{
                label: 'Accuracy',
                data: classical.map(r => r.accuracy * 100).concat([quantum.accuracy * 100]),
                backgroundColor: ['#0d6efd', '#6c757d', '#198754'],
            }]
        },
        options: {
            scales: { y: { beginAtZero: true, max: 100 } },
            plugins: { legend: { display: false } }
        }
    });
}

// API calls
function runClassical() {
    const params = {
        n_samples: samplesSlider.value,
        noise: noiseSlider.value,
        factor: factorSlider.value
    };
    document.getElementById('classical_results').innerHTML = '<div class="spinner-border text-primary" role="status"></div> Training...';
    document.getElementById('classical_img_area').innerHTML = '';
    fetch('/api/run_classical', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(params)
    })
    .then(res => res.json())
    .then(data => {
        const results = data.results;
        let html = '<ul class="list-group">';
        results.forEach(r => {
            html += `<li class="list-group-item">${r.name}: <b>${(r.accuracy*100).toFixed(2)}%</b> (Train: ${r.train_time.toFixed(3)}s)</li>`;
        });
        html += '</ul>';
        document.getElementById('classical_results').innerHTML = html;
        // Show images
        let imgHtml = '';
        data.images.forEach(img => {
            imgHtml += `<img src="/static/${img.id}.png" alt="${img.id}" class="img-fluid rounded shadow mx-2" style="max-width:320px;">`;
        });
        document.getElementById('classical_img_area').innerHTML = imgHtml;
        // If quantum already run, update chart
        if (window.lastQuantum) renderChart(results, window.lastQuantum);
    });
}

function runQuantum() {
    const params = {
        n_samples: samplesSlider.value,
        noise: noiseSlider.value,
        factor: factorSlider.value
    };
    document.getElementById('quantum_results').innerHTML = '<div class="spinner-border text-success" role="status"></div> Training...';
    document.getElementById('quantum_img_area').innerHTML = '';
    fetch('/api/run_quantum', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(params)
    })
    .then(res => res.json())
    .then(data => {
        const r = data.result;
        let html = `<div class="alert alert-success">Quantum SVM: <b>${(r.accuracy*100).toFixed(2)}%</b> (Train: ${r.train_time.toFixed(3)}s)`;
        html += `<div class='text-muted mt-1' style='font-size:0.95em;'>Feature Map: ${r.name}</div></div>`;
        document.getElementById('quantum_results').innerHTML = html;
        // Show quantum image
        if (data.image && data.image.id) {
            document.getElementById('quantum_img_area').innerHTML = `<img src="/static/${data.image.id}.png" alt="${data.image.id}" class="img-fluid rounded shadow" style="max-width:320px;">`;
        }
        window.lastQuantum = r;
        // If classical already run, update chart
        if (document.getElementById('classical_results').querySelector('ul')) {
            const classical = Array.from(document.getElementById('classical_results').querySelectorAll('li')).map(li => {
                const name = li.textContent.split(':')[0];
                const acc = parseFloat(li.textContent.match(/([\d.]+)%/)[1])/100;
                const train = parseFloat(li.textContent.match(/Train: ([\d.]+)s/)[1]);
                return { name, accuracy: acc, train_time: train };
            });
            renderChart(classical, r);
        }
    });
}

document.getElementById('run_classical').onclick = runClassical;
document.getElementById('run_quantum').onclick = runQuantum;
