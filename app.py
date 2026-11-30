from flask import Flask, jsonify, render_template_string, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# ---------------------------------------------------------
# 1. LOAD RANDOM FOREST MODELS (scikit-learn 1.6.1)
# ---------------------------------------------------------
try:
    course_model = joblib.load("CourseName_model (2).pkl")
    clg_model = joblib.load("Clgname_model (2).pkl")
except Exception as e:
    raise RuntimeError(
        f"Failed to load .pkl models. Ensure scikit-learn==1.6.1 is installed. Error: {e}"
    )

# Feature names verified from your pickle files:
# course_model: ['Merit Number', 'MHTCET Percentile', 'Gender', 'Category', 'Seat Alloted', 'Institute Name']
# clg_model:    ['Merit Number', 'MHTCET Percentile', 'Gender', 'Category', 'Seat Alloted', 'Course Name']

# ---------------------------------------------------------
# 2. MODERN POWER BI-STYLE FRONTEND TEMPLATE
# ---------------------------------------------------------
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MHT-CET Admission AI | Power BI Analytics Studio</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        body { font-family: 'Inter', sans-serif; background-color: #F3F2F1; color: #201F1E; }
        .pbi-topbar { background: linear-gradient(90deg, #111111 0%, #1E1E1E 100%); border-bottom: 3px solid #F2C811; }
        .pbi-card { background: #FFFFFF; border-radius: 8px; box-shadow: 0 2px 6px rgba(0,0,0,0.08); border-top: 3px solid #F2C811; transition: transform 0.15s ease; }
        .pbi-card:hover { transform: translateY(-2px); }
        .pbi-card-teal { border-top-color: #01B8AA; }
        .pbi-card-coral { border-top-color: #FD625E; }
        .pbi-card-slate { border-top-color: #374649; }
        input[type="range"] { accent-color: #F2C811; }
    </style>
</head>
<body class="min-h-screen flex flex-col">

    <!-- TOP POWER BI RIBBON HEADER -->
    <header class="pbi-topbar text-white px-6 py-3.5 flex flex-wrap items-center justify-between shadow-md">
        <div class="flex items-center space-x-3">
            <div class="bg-[#F2C811] text-black font-bold px-2.5 py-1 rounded text-sm tracking-wide">BI</div>
            <div>
                <h1 class="text-lg font-bold tracking-tight">MHT-CET College & Course Predictor</h1>
                <p class="text-xs text-gray-400">Dual Random Forest Inference Engine • Real-Time Probability Slicer</p>
            </div>
        </div>
        <div class="flex items-center space-x-3 mt-2 sm:mt-0">
            <span id="statusBadge" class="text-xs bg-emerald-900/60 text-emerald-300 border border-emerald-500/40 px-3 py-1 rounded-full">
                ● Models Active (RF v1.6.1)
            </span>
        </div>
    </header>

    <!-- MAIN WORKSPACE -->
    <div class="flex-1 flex flex-col lg:flex-row">

        <!-- LEFT SLICER PANE (POWER BI FILTERS) -->
        <aside class="w-full lg:w-80 bg-white border-r border-gray-200 p-5 shadow-sm flex-shrink-0">
            <div class="flex items-center justify-between border-b pb-3 mb-4">
                <h2 class="text-sm font-bold uppercase tracking-wider text-gray-700">🎛️ Slicers & Inputs</h2>
                <button onclick="runPrediction()" class="text-xs bg-[#111111] hover:bg-gray-800 text-[#F2C811] font-semibold px-3 py-1.5 rounded transition">
                    Refresh Visuals
                </button>
            </div>

            <!-- Prediction Mode Slicer -->
            <div class="mb-4">
                <label class="block text-xs font-semibold text-gray-600 uppercase mb-1.5">Prediction Mode</label>
                <select id="mode" onchange="toggleInputs(); runPrediction();" class="w-full bg-gray-50 border border-gray-300 rounded-md px-3 py-2 text-sm font-medium focus:outline-none focus:border-[#F2C811]">
                    <option value="both">Two-Stage (Course ➔ College)</option>
                    <option value="college">Predict College (Given Course)</option>
                    <option value="course">Predict Course (Given College)</option>
                </select>
            </div>

            <!-- Merit Number -->
            <div class="mb-4">
                <label class="block text-xs font-semibold text-gray-600 uppercase mb-1">Merit Number</label>
                <input type="number" id="merit_no" value="12500" min="1" max="250000" onchange="runPrediction()"
                    class="w-full bg-gray-50 border border-gray-300 rounded-md px-3 py-2 text-sm focus:outline-none focus:border-[#F2C811]">
            </div>

            <!-- MHT-CET Percentile Slider -->
            <div class="mb-4">
                <div class="flex justify-between text-xs font-semibold text-gray-600 uppercase mb-1">
                    <span>MHT-CET Percentile</span>
                    <span id="pctVal" class="text-black font-bold">92.50%</span>
                </div>
                <input type="range" id="percentile" min="0" max="100" step="0.05" value="92.50"
                    oninput="document.getElementById('pctVal').innerText = parseFloat(this.value).toFixed(2) + '%'"
                    onchange="runPrediction()" class="w-full cursor-pointer">
            </div>

            <div class="grid grid-cols-2 gap-3 mb-4">
                <div>
                    <label class="block text-xs font-semibold text-gray-600 uppercase mb-1">Gender ID</label>
                    <input type="number" id="gender" value="0" min="0" onchange="runPrediction()"
                        class="w-full bg-gray-50 border border-gray-300 rounded-md px-3 py-1.5 text-sm">
                </div>
                <div>
                    <label class="block text-xs font-semibold text-gray-600 uppercase mb-1">Category ID</label>
                    <input type="number" id="category" value="0" min="0" onchange="runPrediction()"
                        class="w-full bg-gray-50 border border-gray-300 rounded-md px-3 py-1.5 text-sm">
                </div>
            </div>

            <div class="mb-4">
                <label class="block text-xs font-semibold text-gray-600 uppercase mb-1">Seat Allotted ID</label>
                <input type="number" id="seat_allotted" value="0" min="0" onchange="runPrediction()"
                    class="w-full bg-gray-50 border border-gray-300 rounded-md px-3 py-1.5 text-sm">
            </div>

            <!-- Conditional Target Inputs -->
            <div id="courseInputBox" class="mb-4">
                <label class="block text-xs font-semibold text-gray-600 uppercase mb-1">Input Course ID</label>
                <input type="number" id="known_course" value="0" min="0" onchange="runPrediction()"
                    class="w-full bg-amber-50/50 border border-amber-300 rounded-md px-3 py-1.5 text-sm">
            </div>

            <div id="clgInputBox" class="mb-4">
                <label class="block text-xs font-semibold text-gray-600 uppercase mb-1">Input Institute ID</label>
                <input type="number" id="known_clg" value="0" min="0" onchange="runPrediction()"
                    class="w-full bg-teal-50/50 border border-teal-300 rounded-md px-3 py-1.5 text-sm">
            </div>

            <button onclick="runPrediction()" class="w-full bg-[#F2C811] hover:bg-yellow-400 text-black font-bold py-2.5 rounded-md shadow-sm text-sm transition">
                ⚡ Run Live Prediction
            </button>
        </aside>

        <!-- RIGHT POWER BI REPORT CANVAS -->
        <main class="flex-1 p-6 space-y-6 overflow-y-auto">

            <!-- KPI CARDS ROW -->
            <div class="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-5">
                <div class="pbi-card p-5">
                    <p class="text-xs font-bold uppercase text-gray-500">Predicted Institute ID</p>
                    <p id="kpiClg" class="text-3xl font-extrabold text-gray-900 mt-1">--</p>
                    <p class="text-xs text-gray-400 mt-1">Target Class Output</p>
                </div>
                <div class="pbi-card pbi-card-teal p-5">
                    <p class="text-xs font-bold uppercase text-gray-500">Predicted Course ID</p>
                    <p id="kpiCourse" class="text-3xl font-extrabold text-gray-900 mt-1">--</p>
                    <p class="text-xs text-gray-400 mt-1">Target Class Output</p>
                </div>
                <div class="pbi-card pbi-card-coral p-5">
                    <p class="text-xs font-bold uppercase text-gray-500">College Confidence</p>
                    <p id="kpiClgConf" class="text-3xl font-extrabold text-[#01B8AA] mt-1">--%</p>
                    <p class="text-xs text-gray-400 mt-1">Top-1 RF Tree Vote Share</p>
                </div>
                <div class="pbi-card pbi-card-slate p-5">
                    <p class="text-xs font-bold uppercase text-gray-500">Course Confidence</p>
                    <p id="kpiCourseConf" class="text-3xl font-extrabold text-[#374649] mt-1">--%</p>
                    <p class="text-xs text-gray-400 mt-1">Top-1 RF Tree Vote Share</p>
                </div>
            </div>

            <!-- CHARTS ROW 1: TOP RECOMMENDATIONS -->
            <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
                <div class="bg-white p-5 rounded-lg shadow-sm border border-gray-200">
                    <div class="flex justify-between items-center mb-3">
                        <h3 class="text-sm font-bold text-gray-800">🏛️ Top 10 Institute Recommendations (%)</h3>
                        <span class="text-xs text-gray-400">predict_proba</span>
                    </div>
                    <div class="h-72">
                        <canvas id="clgChart"></canvas>
                    </div>
                </div>

                <div class="bg-white p-5 rounded-lg shadow-sm border border-gray-200">
                    <div class="flex justify-between items-center mb-3">
                        <h3 class="text-sm font-bold text-gray-800">📚 Top 10 Course Recommendations (%)</h3>
                        <span class="text-xs text-gray-400">predict_proba</span>
                    </div>
                    <div class="h-72">
                        <canvas id="courseChart"></canvas>
                    </div>
                </div>
            </div>

            <!-- CHARTS ROW 2: FEATURE IMPORTANCE & TABLE -->
            <div class="grid grid-cols-1 lg:grid-cols-3 gap-6">
                <div class="lg:col-span-2 bg-white p-5 rounded-lg shadow-sm border border-gray-200">
                    <h3 class="text-sm font-bold text-gray-800 mb-3">🔍 Random Forest Feature Importance Comparison</h3>
                    <div class="h-64">
                        <canvas id="fiChart"></canvas>
                    </div>
                </div>

                <div class="bg-white p-5 rounded-lg shadow-sm border border-gray-200 overflow-x-auto">
                    <h3 class="text-sm font-bold text-gray-800 mb-3">📋 Top Ranked Matches</h3>
                    <table class="w-full text-left border-collapse text-xs">
                        <thead>
                            <tr class="border-b-2 border-gray-200 text-gray-500 uppercase">
                                <th class="py-2">Rank</th>
                                <th class="py-2">Type</th>
                                <th class="py-2">Class ID</th>
                                <th class="py-2 text-right">Prob</th>
                            </tr>
                        </thead>
                        <tbody id="summaryTable" class="divide-y divide-gray-100"></tbody>
                    </table>
                </div>
            </div>

        </main>
    </div>

    <script>
        let clgChartInstance = null;
        let courseChartInstance = null;
        let fiChartInstance = null;

        function toggleInputs() {
            const mode = document.getElementById('mode').value;
            document.getElementById('courseInputBox').style.display = (mode === 'course') ? 'none' : 'block';
            document.getElementById('clgInputBox').style.display = (mode === 'college') ? 'none' : 'block';
        }

        async function runPrediction() {
            const payload = {
                mode: document.getElementById('mode').value,
                merit_no: parseFloat(document.getElementById('merit_no').value) || 1,
                percentile: parseFloat(document.getElementById('percentile').value) || 0,
                gender: parseInt(document.getElementById('gender').value) || 0,
                category: parseInt(document.getElementById('category').value) || 0,
                seat_allotted: parseInt(document.getElementById('seat_allotted').value) || 0,
                known_course: parseInt(document.getElementById('known_course').value) || 0,
                known_clg: parseInt(document.getElementById('known_clg').value) || 0
            };

            const res = await fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            const data = await res.json();

            // Update KPI Cards
            document.getElementById('kpiClg').innerText = data.pred_clg;
            document.getElementById('kpiCourse').innerText = data.pred_course;
            document.getElementById('kpiClgConf').innerText = data.clg_conf;
            document.getElementById('kpiCourseConf').innerText = data.course_conf;

            // Update College Bar Chart
            if (clgChartInstance) clgChartInstance.destroy();
            clgChartInstance = new Chart(document.getElementById('clgChart'), {
                type: 'bar',
                data: {
                    labels: data.top_clgs.map(x => 'ID ' + x.id),
                    datasets: [{
                        label: 'Probability (%)',
                        data: data.top_clgs.map(x => x.prob),
                        backgroundColor: '#01B8AA',
                        borderRadius: 4
                    }]
                },
                options: { indexAxis: 'y', responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } }
            });

            // Update Course Bar Chart
            if (courseChartInstance) courseChartInstance.destroy();
            courseChartInstance = new Chart(document.getElementById('courseChart'), {
                type: 'bar',
                data: {
                    labels: data.top_courses.map(x => 'ID ' + x.id),
                    datasets: [{
                        label: 'Probability (%)',
                        data: data.top_courses.map(x => x.prob),
                        backgroundColor: '#F2C811',
                        borderRadius: 4
                    }]
                },
                options: { indexAxis: 'y', responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } }
            });

            // Update Feature Importance Chart
            if (fiChartInstance) fiChartInstance.destroy();
            fiChartInstance = new Chart(document.getElementById('fiChart'), {
                type: 'bar',
                data: {
                    labels: data.feature_importance.labels,
                    datasets: [
                        { label: 'College Model', data: data.feature_importance.clg, backgroundColor: '#01B8AA' },
                        { label: 'Course Model', data: data.feature_importance.course, backgroundColor: '#374649' }
                    ]
                },
                options: { responsive: true, maintainAspectRatio: false }
            });

            // Update Summary Table
            const tbody = document.getElementById('summaryTable');
            tbody.innerHTML = '';
            data.top_clgs.slice(0, 4).forEach((item, idx) => {
                tbody.innerHTML += `<tr><td class="py-1.5 font-semibold">#${idx+1}</td><td class="py-1.5 text-teal-700">Institute</td><td class="py-1.5 font-mono">${item.id}</td><td class="py-1.5 text-right font-bold">${item.prob}%</td></tr>`;
            });
            data.top_courses.slice(0, 4).forEach((item, idx) => {
                tbody.innerHTML += `<tr><td class="py-1.5 font-semibold">#${idx+1}</td><td class="py-1.5 text-amber-700">Course</td><td class="py-1.5 font-mono">${item.id}</td><td class="py-1.5 text-right font-bold">${item.prob}%</td></tr>`;
            });
        }

        window.onload = () => { toggleInputs(); runPrediction(); };
    </script>
</body>
</html>
"""

# ---------------------------------------------------------
# 3. FLASK ROUTES
# ---------------------------------------------------------
@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json()
    mode = data.get("mode", "both")
    merit_no = data.get("merit_no", 12500)
    percentile = data.get("percentile", 92.5)
    gender = data.get("gender", 0)
    category = data.get("category", 0)
    seat_allotted = data.get("seat_allotted", 0)
    known_course = data.get("known_course", 0)
    known_clg = data.get("known_clg", 0)

    top_clgs, top_courses = [], []
    clg_conf, course_conf = "N/A", "N/A"

    if mode == "course":
        X_course = pd.DataFrame(
            [[merit_no, percentile, gender, category, seat_allotted, known_clg]],
            columns=course_model.feature_names_in_,
        )
        pred_course = int(course_model.predict(X_course)[0])
        c_probs = course_model.predict_proba(X_course)[0]
        course_conf = f"{np.max(c_probs)*100:.1f}%"
        pred_clg = known_clg

        top_idx = np.argsort(c_probs)[::-1][:10]
        top_courses = [
            {"id": int(course_model.classes_[i]), "prob": round(float(c_probs[i] * 100), 2)}
            for i in top_idx
        ]

    elif mode == "college":
        X_clg = pd.DataFrame(
            [[merit_no, percentile, gender, category, seat_allotted, known_course]],
            columns=clg_model.feature_names_in_,
        )
        pred_clg = int(clg_model.predict(X_clg)[0])
        i_probs = clg_model.predict_proba(X_clg)[0]
        clg_conf = f"{np.max(i_probs)*100:.1f}%"
        pred_course = known_course

        top_idx = np.argsort(i_probs)[::-1][:10]
        top_clgs = [
            {"id": int(clg_model.classes_[i]), "prob": round(float(i_probs[i] * 100), 2)}
            for i in top_idx
        ]

    else:  # Two-Stage Prediction: Predict Course first -> Feed into College Model
        X_course = pd.DataFrame(
            [[merit_no, percentile, gender, category, seat_allotted, known_clg]],
            columns=course_model.feature_names_in_,
        )
        pred_course = int(course_model.predict(X_course)[0])
        c_probs = course_model.predict_proba(X_course)[0]
        course_conf = f"{np.max(c_probs)*100:.1f}%"

        top_c_idx = np.argsort(c_probs)[::-1][:10]
        top_courses = [
            {"id": int(course_model.classes_[i]), "prob": round(float(c_probs[i] * 100), 2)}
            for i in top_c_idx
        ]

        X_clg = pd.DataFrame(
            [[merit_no, percentile, gender, category, seat_allotted, pred_course]],
            columns=clg_model.feature_names_in_,
        )
        pred_clg = int(clg_model.predict(X_clg)[0])
        i_probs = clg_model.predict_proba(X_clg)[0]
        clg_conf = f"{np.max(i_probs)*100:.1f}%"

        top_i_idx = np.argsort(i_probs)[::-1][:10]
        top_clgs = [
            {"id": int(clg_model.classes_[i]), "prob": round(float(i_probs[i] * 100), 2)}
            for i in top_i_idx
        ]

    return jsonify({
        "pred_clg": pred_clg,
        "pred_course": pred_course,
        "clg_conf": clg_conf,
        "course_conf": course_conf,
        "top_clgs": top_clgs,
        "top_courses": top_courses,
        "feature_importance": {
            "labels": ["Merit No", "Percentile", "Gender", "Category", "Seat Alloted", "Target Counterpart"],
            "clg": [round(float(x), 4) for x in clg_model.feature_importances_],
            "course": [round(float(x), 4) for x in course_model.feature_importances_],
        },
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
