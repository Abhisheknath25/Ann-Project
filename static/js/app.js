/**
 * IrisAI Interactive Web Application Logic
 */

document.addEventListener('DOMContentLoaded', () => {
    // State
    const state = {
        currentModel: 'ann',
        isLivePredict: true,
        debounceTimer: null,
        trainingChart: null,
        modelMeta: null,
        batchResults: []
    };

    // DOM Elements
    const elements = {
        // Model switch
        btnModelAnn: document.getElementById('btn-model-ann'),
        btnModelPercep: document.getElementById('btn-model-percep'),
        
        // Tabs
        tabBtns: document.querySelectorAll('.tab-btn'),
        tabPanes: document.querySelectorAll('.tab-pane'),

        // Sliders and Numbers
        sliderSL: document.getElementById('slider-sepal-length'),
        numSL: document.getElementById('num-sepal-length'),
        sliderSW: document.getElementById('slider-sepal-width'),
        numSW: document.getElementById('num-sepal-width'),
        sliderPL: document.getElementById('slider-petal-length'),
        numPL: document.getElementById('num-petal-length'),
        sliderPW: document.getElementById('slider-petal-width'),
        numPW: document.getElementById('num-petal-width'),

        // Controls
        toggleLive: document.getElementById('toggle-live-predict'),
        btnPredict: document.getElementById('btn-predict'),
        btnReset: document.getElementById('btn-reset'),
        btnRandom: document.getElementById('btn-random-sample'),
        presetPills: document.querySelectorAll('.preset-pill[data-sl]'),

        // Result Card
        resultCard: document.getElementById('result-hero-card'),
        resModelBadge: document.getElementById('res-model-badge'),
        resSpeciesImg: document.getElementById('res-species-img'),
        resSpeciesName: document.getElementById('res-species-name'),
        resBotanicalName: document.getElementById('res-botanical-name'),
        resSpeciesDesc: document.getElementById('res-species-desc'),
        resConfidenceBadge: document.getElementById('res-confidence-badge'),
        resCharacteristicText: document.getElementById('res-characteristic-text'),

        // Probability Bars
        pctSetosa: document.getElementById('pct-setosa'),
        fillSetosa: document.getElementById('fill-setosa'),
        pctVersicolor: document.getElementById('pct-versicolor'),
        fillVersicolor: document.getElementById('fill-versicolor'),
        pctVirginica: document.getElementById('pct-virginica'),
        fillVirginica: document.getElementById('fill-virginica'),

        // Morphometry Geometry
        svgPetalTop: document.getElementById('svg-petal-top'),
        svgPetalLeft: document.getElementById('svg-petal-left'),
        svgPetalRight: document.getElementById('svg-petal-right'),
        svgSepalLeft: document.getElementById('svg-sepal-left'),
        svgSepalRight: document.getElementById('svg-sepal-right'),
        morphRatioBadge: document.getElementById('morph-ratio-badge'),
        valSepalArea: document.getElementById('val-sepal-area'),
        valPetalArea: document.getElementById('val-petal-area'),
        statSepalComp: document.getElementById('stat-sepal-comp'),
        statPetalComp: document.getElementById('stat-petal-comp'),

        // Batch CSV
        csvDropzone: document.getElementById('csv-dropzone'),
        csvFileInput: document.getElementById('csv-file-input'),
        batchControls: document.getElementById('batch-controls'),
        batchTableWrapper: document.getElementById('batch-table-wrapper'),
        batchTableBody: document.getElementById('batch-table-body'),
        btnExportCsv: document.getElementById('btn-export-csv'),
        chipTotalRows: document.getElementById('chip-total-rows'),
        chipSetosaCount: document.getElementById('chip-setosa-count'),
        chipVersicolorCount: document.getElementById('chip-versicolor-count'),
        chipVirginicaCount: document.getElementById('chip-virginica-count'),

        // Model Metrics
        kpiAnnAcc: document.getElementById('kpi-ann-acc'),
        kpiPercepAcc: document.getElementById('kpi-percep-acc'),
        kpiLoss: document.getElementById('kpi-loss'),
        cmContainer: document.getElementById('cm-container'),

        // API Tester
        btnSendApi: document.getElementById('btn-send-api'),
        apiRequestBody: document.getElementById('api-request-body'),
        apiResponseBody: document.getElementById('api-response-body'),
        apiStatusCode: document.getElementById('api-status-code')
    };

    // ==========================================
    // 1. Initial Setup & Event Listeners
    // ==========================================
    function init() {
        setupTabs();
        setupModelSwitch();
        setupInputSync();
        setupPresets();
        setupBatchDropzone();
        setupApiConsole();
        fetchModelInfo();
        
        // Initial prediction
        executePrediction();
    }

    // ==========================================
    // 2. Tab Switching
    // ==========================================
    function setupTabs() {
        elements.tabBtns.forEach(btn => {
            btn.addEventListener('click', () => {
                const targetTabId = btn.getAttribute('data-tab');
                
                elements.tabBtns.forEach(b => b.classList.remove('active'));
                elements.tabPanes.forEach(p => p.classList.remove('active'));

                btn.classList.add('active');
                const targetPane = document.getElementById(targetTabId);
                if (targetPane) {
                    targetPane.classList.add('active');
                }

                // If metrics tab opened, re-render chart to ensure correct canvas sizing
                if (targetTabId === 'tab-metrics' && state.modelMeta) {
                    renderTrainingChart(state.modelMeta.training_history);
                }
            });
        });
    }

    // ==========================================
    // 3. Model Switcher (ANN vs Perceptron)
    // ==========================================
    function setupModelSwitch() {
        elements.btnModelAnn.addEventListener('click', () => {
            state.currentModel = 'ann';
            elements.btnModelAnn.classList.add('active');
            elements.btnModelPercep.classList.remove('active');
            executePrediction();
        });

        elements.btnModelPercep.addEventListener('click', () => {
            state.currentModel = 'perceptron';
            elements.btnModelPercep.classList.add('active');
            elements.btnModelAnn.classList.remove('active');
            executePrediction();
        });
    }

    // ==========================================
    // 4. Inputs Synchronization & Debounce
    // ==========================================
    function setupInputSync() {
        const pairs = [
            { slider: elements.sliderSL, num: elements.numSL },
            { slider: elements.sliderSW, num: elements.numSW },
            { slider: elements.sliderPL, num: elements.numPL },
            { slider: elements.sliderPW, num: elements.numPW }
        ];

        pairs.forEach(({ slider, num }) => {
            // Slider changes number
            slider.addEventListener('input', () => {
                num.value = slider.value;
                onDimensionChange();
            });

            // Number changes slider
            num.addEventListener('input', () => {
                slider.value = num.value;
                onDimensionChange();
            });
        });

        // Live prediction toggle
        elements.toggleLive.addEventListener('change', (e) => {
            state.isLivePredict = e.target.checked;
        });

        // Manual Predict Button
        elements.btnPredict.addEventListener('click', () => {
            executePrediction();
        });

        // Reset Button
        elements.btnReset.addEventListener('click', () => {
            setSliderValues(5.1, 3.5, 1.4, 0.2);
            executePrediction();
        });
    }

    function onDimensionChange() {
        updateFlowerSVG();
        updateGeometryStats();
        if (state.isLivePredict) {
            debouncePrediction();
        }
    }

    function debouncePrediction() {
        clearTimeout(state.debounceTimer);
        state.debounceTimer = setTimeout(() => {
            executePrediction();
        }, 120);
    }

    function setSliderValues(sl, sw, pl, pw) {
        elements.sliderSL.value = sl; elements.numSL.value = sl;
        elements.sliderSW.value = sw; elements.numSW.value = sw;
        elements.sliderPL.value = pl; elements.numPL.value = pl;
        elements.sliderPW.value = pw; elements.numPW.value = pw;
        onDimensionChange();
    }

    // ==========================================
    // 5. Preset Samples
    // ==========================================
    function setupPresets() {
        elements.presetPills.forEach(pill => {
            pill.addEventListener('click', () => {
                const sl = parseFloat(pill.getAttribute('data-sl'));
                const sw = parseFloat(pill.getAttribute('data-sw'));
                const pl = parseFloat(pill.getAttribute('data-pl'));
                const pw = parseFloat(pill.getAttribute('data-pw'));
                setSliderValues(sl, sw, pl, pw);
                executePrediction();
            });
        });

        elements.btnRandom.addEventListener('click', () => {
            // Generate realistic random sample
            const sl = +(4.3 + Math.random() * 3.5).toFixed(1);
            const sw = +(2.0 + Math.random() * 2.3).toFixed(1);
            const pl = +(1.0 + Math.random() * 5.8).toFixed(1);
            const pw = +(0.1 + Math.random() * 2.4).toFixed(1);
            setSliderValues(sl, sw, pl, pw);
            executePrediction();
        });
    }

    // ==========================================
    // 6. Execute Prediction API Call
    // ==========================================
    async function executePrediction() {
        const payload = {
            sepal_length: parseFloat(elements.numSL.value),
            sepal_width: parseFloat(elements.numSW.value),
            petal_length: parseFloat(elements.numPL.value),
            petal_width: parseFloat(elements.numPW.value),
            model_type: state.currentModel
        };

        try {
            const res = await fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            const data = await res.json();
            if (data.success) {
                renderPredictionResults(data);
            } else {
                console.error("Prediction failed:", data.error);
            }
        } catch (err) {
            console.error("Network error on predict:", err);
        }
    }

    // ==========================================
    // 7. Render Prediction UI Results
    // ==========================================
    function renderPredictionResults(data) {
        const species = data.predicted_species;
        const info = data.species_info;
        const probs = data.probabilities;

        // Model Badge
        elements.resModelBadge.textContent = data.model_used;

        // Species Hero Details
        elements.resSpeciesName.textContent = info.short_name ? `Iris ${info.short_name}` : species;
        elements.resBotanicalName.textContent = info.botanical_name || '';
        elements.resSpeciesDesc.textContent = info.description || '';
        elements.resConfidenceBadge.textContent = `${data.confidence_percentage}% Confidence`;
        elements.resCharacteristicText.textContent = info.petal_category || '';

        // Dynamic Image
        const imgMap = {
            'setosa': '/static/images/setosa.jpg',
            'versicolor': '/static/images/versicolor.jpg',
            'virginica': '/static/images/virginica.jpg'
        };
        elements.resSpeciesImg.src = imgMap[species] || '/static/images/setosa.jpg';

        // Glow Color on Hero Card
        elements.resultCard.style.boxShadow = `var(--shadow-glow-${species})`;
        elements.resultCard.style.borderColor = `var(--iris-${species})`;

        // Probability Bars
        const pSetosa = probs.setosa ? probs.setosa.percentage : 0;
        const pVersicolor = probs.versicolor ? probs.versicolor.percentage : 0;
        const pVirginica = probs.virginica ? probs.virginica.percentage : 0;

        elements.pctSetosa.textContent = `${pSetosa.toFixed(1)}%`;
        elements.fillSetosa.style.width = `${pSetosa}%`;

        elements.pctVersicolor.textContent = `${pVersicolor.toFixed(1)}%`;
        elements.fillVersicolor.style.width = `${pVersicolor}%`;

        elements.pctVirginica.textContent = `${pVirginica.toFixed(1)}%`;
        elements.fillVirginica.style.width = `${pVirginica}%`;
    }

    // ==========================================
    // 8. Morphometry Geometry SVG & Stats
    // ==========================================
    function updateFlowerSVG() {
        const sl = parseFloat(elements.numSL.value) || 5.1;
        const sw = parseFloat(elements.numSW.value) || 3.5;
        const pl = parseFloat(elements.numPL.value) || 1.4;
        const pw = parseFloat(elements.numPW.value) || 0.2;

        // Scale factors relative to canvas center (150, 140)
        const petalScaleY = Math.min(Math.max((pl / 4.0), 0.3), 1.7);
        const petalScaleX = Math.min(Math.max((pw / 1.3), 0.3), 1.8);
        const sepalScaleY = Math.min(Math.max((sl / 5.8), 0.4), 1.6);
        const sepalScaleX = Math.min(Math.max((sw / 3.0), 0.4), 1.6);

        // Top Petal: morph height based on petal length and width
        const pTopY = 140 - (90 * petalScaleY);
        const pTopWidth = 25 * petalScaleX;
        elements.svgPetalTop.setAttribute('d', 
            `M150,140 C${150 - pTopWidth},${140 - 30 * petalScaleY} ${150 - pTopWidth},${pTopY + 10} 150,${pTopY} C${150 + pTopWidth},${pTopY + 10} ${150 + pTopWidth},${140 - 30 * petalScaleY} 150,140`
        );

        // Left & Right Petals
        const pSideLength = 55 * petalScaleY;
        const pSideW = 20 * petalScaleX;
        elements.svgPetalLeft.setAttribute('d', 
            `M150,140 C${150 - 20 * petalScaleX},125 ${150 - pSideLength - 10},${140 - pSideLength * 0.7} ${150 - pSideLength},${140 - pSideLength * 0.9} C${150 - pSideLength + pSideW},${140 - pSideLength * 0.9 - 10} ${150 - 5},115 150,140`
        );
        elements.svgPetalRight.setAttribute('d', 
            `M150,140 C${150 + 20 * petalScaleX},125 ${150 + pSideLength + 10},${140 - pSideLength * 0.7} ${150 + pSideLength},${140 - pSideLength * 0.9} C${150 + pSideLength - pSideW},${140 - pSideLength * 0.9 - 10} ${150 + 5},115 150,140`
        );

        // Left & Right Sepals (Fall petals)
        const sFallLen = 50 * sepalScaleY;
        const sFallW = 40 * sepalScaleX;
        elements.svgSepalLeft.setAttribute('d',
            `M150,140 C${150 - sFallW},130 ${150 - sFallW - 15},${140 + sFallLen * 0.7} ${150 - sFallW * 0.6},${140 + sFallLen} C${150 - 10},${140 + sFallLen + 5} 148,155 150,140`
        );
        elements.svgSepalRight.setAttribute('d',
            `M150,140 C${150 + sFallW},130 ${150 + sFallW + 15},${140 + sFallLen * 0.7} ${150 + sFallW * 0.6},${140 + sFallLen} C${150 + 10},${140 + sFallLen + 5} 152,155 150,140`
        );

        // Update Ratio badge
        const ratio = (pl / sl).toFixed(2);
        elements.morphRatioBadge.textContent = `Petal/Sepal Ratio: ${ratio}`;
    }

    function updateGeometryStats() {
        const sl = parseFloat(elements.numSL.value) || 5.1;
        const sw = parseFloat(elements.numSW.value) || 3.5;
        const pl = parseFloat(elements.numPL.value) || 1.4;
        const pw = parseFloat(elements.numPW.value) || 0.2;

        const sepalArea = (sl * sw).toFixed(2);
        const petalArea = (pl * pw).toFixed(2);

        elements.valSepalArea.textContent = `${sepalArea} cm²`;
        elements.valPetalArea.textContent = `${petalArea} cm²`;
    }

    // ==========================================
    // 9. Batch CSV Processing
    // ==========================================
    function setupBatchDropzone() {
        const dropzone = elements.csvDropzone;
        const fileInput = elements.csvFileInput;

        dropzone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropzone.classList.add('dragover');
        });

        dropzone.addEventListener('dragleave', () => {
            dropzone.classList.remove('dragover');
        });

        dropzone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropzone.classList.remove('dragover');
            if (e.dataTransfer.files.length > 0) {
                handleFileUpload(e.dataTransfer.files[0]);
            }
        });

        fileInput.addEventListener('change', () => {
            if (fileInput.files.length > 0) {
                handleFileUpload(fileInput.files[0]);
            }
        });

        elements.btnExportCsv.addEventListener('click', exportBatchResultsToCSV);
    }

    async function handleFileUpload(file) {
        if (!file.name.endsWith('.csv')) {
            alert('Please upload a valid .csv file.');
            return;
        }

        const formData = new FormData();
        formData.append('file', file);
        formData.append('model_type', state.currentModel);

        try {
            const res = await fetch('/api/predict-batch', {
                method: 'POST',
                body: formData
            });

            const data = await res.json();
            if (data.success) {
                state.batchResults = data.predictions;
                renderBatchTable(data.predictions);
            } else {
                alert('Batch prediction error: ' + data.error);
            }
        } catch (err) {
            console.error('Batch upload error:', err);
            alert('Failed to process batch CSV file.');
        }
    }

    function renderBatchTable(predictions) {
        elements.batchControls.style.display = 'flex';
        elements.batchTableWrapper.style.display = 'block';

        let setosaCount = 0;
        let versicolorCount = 0;
        let virginicaCount = 0;

        elements.batchTableBody.innerHTML = '';

        predictions.forEach((row, i) => {
            if (row.predicted_species === 'setosa') setosaCount++;
            else if (row.predicted_species === 'versicolor') versicolorCount++;
            else if (row.predicted_species === 'virginica') virginicaCount++;

            const probDist = row.setosa_prob !== undefined 
                ? `${row.setosa_prob}% / ${row.versicolor_prob}% / ${row.virginica_prob}%`
                : '100%';

            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td><strong>${i + 1}</strong></td>
                <td>${row.sepal_length}</td>
                <td>${row.sepal_width}</td>
                <td>${row.petal_length}</td>
                <td>${row.petal_width}</td>
                <td><span class="chip chip-${row.predicted_species}">${row.predicted_species.toUpperCase()}</span></td>
                <td><strong>${row.confidence_percentage}%</strong></td>
                <td><code>${probDist}</code></td>
            `;
            elements.batchTableBody.appendChild(tr);
        });

        elements.chipTotalRows.textContent = `${predictions.length} Samples`;
        elements.chipSetosaCount.textContent = `${setosaCount} Setosa`;
        elements.chipVersicolorCount.textContent = `${versicolorCount} Versicolor`;
        elements.chipVirginicaCount.textContent = `${virginicaCount} Virginica`;
    }

    function exportBatchResultsToCSV() {
        if (!state.batchResults.length) return;

        let csv = "Index,Sepal Length,Sepal Width,Petal Length,Petal Width,Predicted Species,Confidence Percentage\n";
        state.batchResults.forEach((r, i) => {
            csv += `${i+1},${r.sepal_length},${r.sepal_width},${r.petal_length},${r.petal_width},${r.predicted_species},${r.confidence_percentage}\n`;
        });

        const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
        const link = document.createElement('a');
        link.href = URL.createObjectURL(blob);
        link.setAttribute('download', 'iris_predictions_export.csv');
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
    }

    // ==========================================
    // 10. Model Info & Metrics
    // ==========================================
    async function fetchModelInfo() {
        try {
            const res = await fetch('/api/model-info');
            const data = await res.json();
            if (data.success) {
                state.modelMeta = data.metadata;
                renderModelMetrics(data.metadata);
            }
        } catch (err) {
            console.error("Error fetching model info:", err);
        }
    }

    function renderModelMetrics(meta) {
        if (!meta) return;

        const metrics = meta.metrics || {};
        if (metrics.ann_accuracy) {
            elements.kpiAnnAcc.textContent = `${(metrics.ann_accuracy * 100).toFixed(1)}%`;
        }
        if (metrics.perceptron_accuracy) {
            elements.kpiPercepAcc.textContent = `${(metrics.perceptron_accuracy * 100).toFixed(1)}%`;
        }
        if (metrics.ann_loss) {
            elements.kpiLoss.textContent = metrics.ann_loss.toFixed(3);
        }

        // Confusion Matrix
        if (metrics.ann_confusion_matrix) {
            renderConfusionMatrix(metrics.ann_confusion_matrix, meta.classes);
        }

        // Training Chart
        if (meta.training_history) {
            renderTrainingChart(meta.training_history);
        }
    }

    function renderConfusionMatrix(matrix, classes) {
        let html = `
            <table class="cm-table">
                <thead>
                    <tr>
                        <th rowspan="2">Actual</th>
                        <th colspan="3">Predicted Species</th>
                    </tr>
                    <tr>
                        <th>Setosa</th>
                        <th>Versicolor</th>
                        <th>Virginica</th>
                    </tr>
                </thead>
                <tbody>
        `;

        const rowLabels = ['Setosa', 'Versicolor', 'Virginica'];
        matrix.forEach((row, i) => {
            html += `<tr><th>${rowLabels[i]}</th>`;
            row.forEach((val, j) => {
                const cellClass = (i === j) ? 'cm-cell-match' : (val > 0 ? 'cm-cell-mismatch' : '');
                html += `<td class="${cellClass}">${val}</td>`;
            });
            html += `</tr>`;
        });

        html += `</tbody></table>`;
        elements.cmContainer.innerHTML = html;
    }

    function renderTrainingChart(history) {
        const ctx = document.getElementById('trainingChart');
        if (!ctx) return;

        if (state.trainingChart) {
            state.trainingChart.destroy();
        }

        const epochs = Array.from({ length: history.accuracy.length }, (_, i) => i + 1);

        state.trainingChart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: epochs,
                datasets: [
                    {
                        label: 'Training Accuracy',
                        data: history.accuracy,
                        borderColor: '#818cf8',
                        backgroundColor: 'rgba(129, 140, 248, 0.1)',
                        borderWidth: 2,
                        tension: 0.3,
                        pointRadius: 0
                    },
                    {
                        label: 'Validation Accuracy',
                        data: history.val_accuracy,
                        borderColor: '#34d399',
                        backgroundColor: 'rgba(52, 211, 153, 0.1)',
                        borderWidth: 2,
                        tension: 0.3,
                        pointRadius: 0
                    },
                    {
                        label: 'Training Loss',
                        data: history.loss,
                        borderColor: '#ec4899',
                        borderWidth: 1.5,
                        borderDash: [4, 4],
                        tension: 0.3,
                        pointRadius: 0,
                        yAxisID: 'y1'
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                interaction: { mode: 'index', intersect: false },
                plugins: {
                    legend: {
                        labels: { color: '#94a3b8', font: { family: 'Inter', size: 12 } }
                    }
                },
                scales: {
                    x: {
                        grid: { color: 'rgba(255, 255, 255, 0.05)' },
                        ticks: { color: '#64748b' }
                    },
                    y: {
                        grid: { color: 'rgba(255, 255, 255, 0.05)' },
                        ticks: { color: '#64748b' },
                        min: 0.5,
                        max: 1.05
                    },
                    y1: {
                        position: 'right',
                        grid: { drawOnChartArea: false },
                        ticks: { color: '#ec4899' },
                        min: 0
                    }
                }
            }
        });
    }

    // ==========================================
    // 11. REST API Console Tester
    // ==========================================
    function setupApiConsole() {
        elements.btnSendApi.addEventListener('click', async () => {
            try {
                const bodyJson = JSON.parse(elements.apiRequestBody.value);
                const startTime = performance.now();

                const res = await fetch('/api/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(bodyJson)
                });

                const duration = Math.round(performance.now() - startTime);
                const data = await res.json();

                elements.apiStatusCode.textContent = `${res.status} ${res.statusText} (${duration}ms)`;
                elements.apiStatusCode.style.color = res.ok ? '#34d399' : '#f87171';
                elements.apiResponseBody.textContent = JSON.stringify(data, null, 2);
            } catch (err) {
                elements.apiStatusCode.textContent = 'Client Error';
                elements.apiStatusCode.style.color = '#f87171';
                elements.apiResponseBody.textContent = 'JSON Parse or Network Error: ' + err.message;
            }
        });
    }

    // Run on start
    init();
});
