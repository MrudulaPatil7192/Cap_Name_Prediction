import json
import os
from flask import Flask, jsonify, render_template_string, request
import joblib
import numpy as np

app = Flask(__name__)

# ---------------------------------------------------------
# 1. LOAD MODELS SAFELY (SUPPORTS BOTH FILENAMES)
# ---------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def resolve_model_path(primary_name, fallback_name):
    p1 = os.path.join(BASE_DIR, primary_name)
    p2 = os.path.join(BASE_DIR, fallback_name)
    if os.path.exists(p1):
        return p1
    if os.path.exists(p2):
        return p2
    raise FileNotFoundError(f"Model not found: {primary_name} or {fallback_name}")


COURSE_MODEL_PATH = resolve_model_path("CourseName_model (2).pkl", "CourseName_model.pkl")
CLG_MODEL_PATH = resolve_model_path("Clgname_model (2).pkl", "Clgname_model.pkl")

course_model = joblib.load(COURSE_MODEL_PATH)
clg_model = joblib.load(CLG_MODEL_PATH)

# ---------------------------------------------------------
# 2. OPTIONAL EXTERNAL LABEL MAPPINGS (mappings.json / encoders)
# ---------------------------------------------------------
DEFAULT_COURSE_NAMES = {
    0: "Computer Engineering",
    1: "Information Technology",
    2: "Electronics & Telecommunication Engineering",
    3: "Artificial Intelligence & Data Science",
    4: "Computer Science & Engineering (AI & ML)",
    5: "Mechanical Engineering",
    6: "Civil Engineering",
    7: "Electrical Engineering",
    8: "Instrumentation & Control Engineering",
    9: "Electronics Engineering",
    10: "Computer Engineering",
    11: "Information Technology",
    12: "Artificial Intelligence & Machine Learning",
    13: "Data Science",
    14: "Cyber Security",
    15: "Chemical Engineering",
    16: "Production Engineering",
    17: "Automation & Robotics",
    18: "Computer Science & Business Systems",
    19: "Electronics & Computer Engineering",
    20: "Bio-Medical Engineering",
    21: "Biotechnology",
}

DEFAULT_COLLEGE_NAMES = {
    0: "VJTI Mumbai (Veermata Jijabai Technological Institute)",
    1: "COEP Technological University, Pune",
    2: "Dr. D. Y. Patil Institute of Technology, Pimpri, Pune",
    3: "PICT Pune (SCTR's Pune Institute of Computer Technology)",
    4: "SPIT Mumbai (Sardar Patel Institute of Technology)",
    5: "DJ Sanghvi College of Engineering, Mumbai",
    6: "Walchand College of Engineering, Sangli",
    7: "KK Wagh Institute of Engineering Education & Research, Nashik",
    8: "MIT Academy of Engineering (MITAOE), Alandi, Pune",
    9: "Vishwakarma Institute of Technology (VIT), Pune",
    10: "Cummins College of Engineering for Women, Pune",
    11: "Rajarshi Shahu College of Engineering (JSPM), Pune",
    12: "Sinhgad College of Engineering, Vadgaon, Pune",
    13: "Fr. Conceicao Rodrigues College of Engineering (CRCE), Bandra",
    14: "Thadomal Shahani Engineering College (TSEC), Mumbai",
    15: "KJ Somaiya College of Engineering, Vidyavihar",
    16: "Ramrao Adik Institute of Technology (DY Patil RAIT), Nerul",
    17: "Pimpri Chinchwad College of Engineering (PCCOE), Pune",
    18: "Government College of Engineering, Amravati",
    19: "Government College of Engineering, Aurangabad (CSMSS/GECA)",
    20: "AISSMS College of Engineering, Pune",
    21: "Bharati Vidyapeeth College of Engineering, Pune",
    22: "Dr. D. Y. Patil College of Engineering, Akurdi, Pune",
    23: "Agnel Charities Fr. C. Rodrigues Institute, Vashi",
}

DEFAULT_GENDER_NAMES = {0: "Female", 1: "Male", 2: "Other"}
DEFAULT_CATEGORY_NAMES = {
    0: "OPEN / GOPEN",
    1: "OBC",
    2: "EWS",
    3: "SC",
    4: "ST",
    5: "NT-A / VJ",
    6: "NT-B",
    7: "NT-C",
    8: "NT-D",
    9: "SEBC",
}
DEFAULT_SEAT_NAMES = {
    0: "GOPENS",
    1: "LOPENS",
    2: "GOBCS",
    3: "LOBCS",
    4: "GSCS",
    5: "LSCS",
    6: "GSTS",
    7: "LSTS",
    8: "GSEBCS",
    9: "LSEBCS",
    25: "TFWS / CAP Seat",
}


def load_label_maps():
    course_map = dict(DEFAULT_COURSE_NAMES)
    college_map = dict(DEFAULT_COLLEGE_NAMES)
    gender_map = dict(DEFAULT_GENDER_NAMES)
    category_map = dict(DEFAULT_CATEGORY_NAMES)
    seat_map = dict(DEFAULT_SEAT_NAMES)

    mapping_json_path = os.path.join(BASE_DIR, "mappings.json")
    if os.path.exists(mapping_json_path):
        try:
            with open(mapping_json_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw.get("courses"), dict):
                course_map.update({int(k): str(v) for k, v in raw["courses"].items()})
            if isinstance(raw.get("colleges"), dict):
                college_map.update({int(k): str(v) for k, v in raw["colleges"].items()})
            if isinstance(raw.get("genders"), dict):
                gender_map.update({int(k): str(v) for k, v in raw["genders"].items()})
            if isinstance(raw.get("categories"), dict):
                category_map.update({int(k): str(v) for k, v in raw["categories"].items()})
            if isinstance(raw.get("seats"), dict):
                seat_map.update({int(k): str(v) for k, v in raw["seats"].items()})
        except Exception:
            pass

    for enc_file, target_dict in [
        ("course_encoder.pkl", course_map),
        ("CourseName_encoder.pkl", course_map),
        ("college_encoder.pkl", college_map),
        ("Clgname_encoder.pkl", college_map),
    ]:
        enc_path = os.path.join(BASE_DIR, enc_file)
        if os.path.exists(enc_path):
            try:
                enc = joblib.load(enc_path)
                if hasattr(enc, "classes_"):
                    for idx, label in enumerate(enc.classes_):
                        target_dict[int(idx)] = str(label)
            except Exception:
                pass

    return course_map, college_map, gender_map, category_map, seat_map


COURSE_MAP, COLLEGE_MAP, GENDER_MAP, CATEGORY_MAP, SEAT_MAP = load_label_maps()


def format_course_name(class_id: int) -> str:
    cid = int(class_id)
    if cid in COURSE_MAP:
        return COURSE_MAP[cid]
    return f"Course #{cid} (Engineering)"


def format_college_name(class_id: int) -> str:
    cid = int(class_id)
    if cid in COLLEGE_MAP:
        return COLLEGE_MAP[cid]
    return f"Institute #{cid} (Engineering)"


def build_combo_label(college_name: str, course_name: str) -> str:
    short_clg = college_name.split("(")[0].strip()
    return f"{short_clg} — {course_name}"


# ---------------------------------------------------------
# 3. FRONTEND DASHBOARD (POWER BI + MULTI-THEME STUDIO)
# ---------------------------------------------------------
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>MHT-CET Admission AI | Power BI Analytics Studio</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet" />
    <style>
        :root {
            --bg-canvas: #F3F2F1;
            --bg-surface: #FFFFFF;
            --bg-sidebar: #FFFFFF;
            --text-main: #201F1E;
            --text-muted: #605E5C;
            --border-subtle: #E1DFDD;
            --header-bg: linear-gradient(90deg, #111111 0%, #222222 100%);
            --header-text: #FFFFFF;
            --accent-primary: #F2C811;
            --accent-secondary: #01B8AA;
            --accent-tertiary: #FD625E;
            --accent-quaternary: #374649;
        }

        body[data-theme="ocean"] {
            --bg-canvas: #EEF6FB;
            --bg-surface: #FFFFFF;
            --bg-sidebar: #F8FCFF;
            --text-main: #0F2942;
            --text-muted: #4A6B8A;
            --border-subtle: #CFE2F3;
            --header-bg: linear-gradient(90deg, #092540 0%, #124E78 100%);
            --header-text: #FFFFFF;
            --accent-primary: #00A8E8;
            --accent-secondary: #007EA7;
            --accent-tertiary: #FF7B54;
            --accent-quaternary: #1B4965;
        }

        body[data-theme="emerald"] {
            --bg-canvas: #EFF8F5;
            --bg-surface: #FFFFFF;
            --bg-sidebar: #F7FCFA;
            --text-main: #102A23;
            --text-muted: #476A60;
            --border-subtle: #C8E6DC;
            --header-bg: linear-gradient(90deg, #0A2E24 0%, #145342 100%);
            --header-text: #FFFFFF;
            --accent-primary: #10B981;
            --accent-secondary: #0D9488;
            --accent-tertiary: #F59E0B;
            --accent-quaternary: #1E3A34;
        }

        body[data-theme="midnight"] {
            --bg-canvas: #0E131F;
            --bg-surface: #161E31;
            --bg-sidebar: #131B2E;
            --text-main: #F1F5F9;
            --text-muted: #94A3B8;
            --border-subtle: #26334D;
            --header-bg: linear-gradient(90deg, #090D16 0%, #17223B 100%);
            --header-text: #F8FAFC;
            --accent-primary: #F2C811;
            --accent-secondary: #2DD4BF;
            --accent-tertiary: #FB7185;
            --accent-quaternary: #818CF8;
        }

        body {
            font-family: 'Inter', sans-serif;
            background-color: var(--bg-canvas);
            color: var(--text-main);
            transition: background-color 0.25s ease, color 0.25s ease;
        }
        .pbi-topbar {
            background: var(--header-bg);
            color: var(--header-text);
            border-bottom: 3px solid var(--accent-primary);
        }
        .pbi-sidebar {
            background-color: var(--bg-sidebar);
            border-color: var(--border-subtle);
        }
        .pbi-panel {
            background-color: var(--bg-surface);
            border-color: var(--border-subtle);
        }
        .pbi-card {
            background-color: var(--bg-surface);
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
            border-top: 4px solid var(--accent-primary);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        .pbi-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 14px rgba(0,0,0,0.12);
        }
        .pbi-card-teal { border-top-color: var(--accent-secondary); }
        .pbi-card-coral { border-top-color: var(--accent-tertiary); }
        .pbi-card-slate { border-top-color: var(--accent-quaternary); }
        .pbi-input {
            background-color: var(--bg-canvas);
            color: var(--text-main);
            border: 1px solid var(--border-subtle);
        }
        .pbi-input:focus {
            outline: none;
            border-color: var(--accent-primary);
        }
        .theme-pill.active {
            outline: 2px solid #FFFFFF;
            transform: scale(1.12);
        }
        input[type="range"] { accent-color: var(--accent-primary); }
    </style>
</head>
<body data-theme="pbi" class="min-h-screen flex flex-col">

    <!-- TOP POWER BI RIBBON HEADER -->
    <header class="pbi-topbar px-6 py-3.5 flex flex-wrap items-center justify-between gap-3 shadow-md">
        <div class="flex items-center space-x-3">
            <div id="biBadge" class="bg-[#F2C811] text-black font-extrabold px-2.5 py-1 rounded text-sm tracking-wide">BI</div>
            <div>
                <h1 class="text-lg font-bold tracking-tight">MHT-CET College & Course Predictor</h1>
                <p class="text-xs opacity-75">Named Institute + Course Inference • Interactive Color Theme & Probability Slicer</p>
            </div>
        </div>

        <div class="flex flex-wrap items-center gap-3">
            <!-- Color Combination Switcher -->
            <div class="flex items-center space-x-2 bg-black/25 px-3 py-1.5 rounded-full border border-white/15">
                <span class="text-[11px] font-semibold uppercase tracking-wider opacity-85">Theme:</span>
                <button type="button" onclick="setTheme('pbi')" title="Power BI Gold & Teal"
                    class="theme-pill active w-4 h-4 rounded-full bg-[#F2C811] border border-black/30 cursor-pointer transition" data-t="pbi"></button>
                <button type="button" onclick="setTheme('ocean')" title="Ocean Blue"
                    class="theme-pill w-4 h-4 rounded-full bg-[#00A8E8] border border-black/30 cursor-pointer transition" data-t="ocean"></button>
                <button type="button" onclick="setTheme('emerald')" title="Emerald Forest"
                    class="theme-pill w-4 h-4 rounded-full bg-[#10B981] border border-black/30 cursor-pointer transition" data-t="emerald"></button>
                <button type="button" onclick="setTheme('midnight')" title="Midnight Dark BI"
                    class="theme-pill w-4 h-4 rounded-full bg-[#6366F1] border border-white/40 cursor-pointer transition" data-t="midnight"></button>
            </div>

            <span class="text-xs bg-emerald-900/60 text-emerald-300 border border-emerald-500/40 px-3 py-1 rounded-full">
                ● Models Active
            </span>
        </div>
    </header>

    <!-- MAIN WORKSPACE -->
    <div class="flex-1 flex flex-col lg:flex-row">
        <!-- LEFT SLICER PANE -->
        <aside class="pbi-sidebar w-full lg:w-80 border-r p-5 shadow-sm flex-shrink-0">
            <div class="flex items-center justify-between border-b border-[var(--border-subtle)] pb-3 mb-4">
                <h2 class="text-sm font-bold uppercase tracking-wider opacity-85">🎛️ Slicers & Inputs</h2>
                <button type="button" onclick="runPrediction()"
                    class="text-xs bg-[#111111] hover:opacity-90 text-[#F2C811] font-semibold px-3 py-1.5 rounded transition cursor-pointer">
                    Refresh
                </button>
            </div>

            <div class="mb-4">
                <label class="block text-xs font-semibold uppercase opacity-75 mb-1.5">Prediction Mode</label>
                <select id="mode" onchange="toggleInputs(); runPrediction();"
                    class="pbi-input w-full rounded-md px-3 py-2 text-sm font-medium">
                    <option value="both">Two-Stage (Course ➔ College)</option>
                    <option value="college">Predict College (Given Course)</option>
                    <option value="course">Predict Course (Given College)</option>
                </select>
            </div>

            <div class="mb-4">
                <label class="block text-xs font-semibold uppercase opacity-75 mb-1">Merit Number</label>
                <input type="number" id="merit_no" value="12477" min="1" max="250000" onchange="runPrediction()"
                    class="pbi-input w-full rounded-md px-3 py-2 text-sm" />
            </div>

            <div class="mb-4">
                <div class="flex justify-between text-xs font-semibold uppercase opacity-75 mb-1">
                    <span>MHT-CET Percentile</span>
                    <span id="pctVal" class="font-bold">72.70%</span>
                </div>
                <input type="range" id="percentile" min="0" max="100" step="0.05" value="72.70"
                    oninput="document.getElementById('pctVal').innerText = parseFloat(this.value).toFixed(2) + '%'"
                    onchange="runPrediction()" class="w-full cursor-pointer" />
            </div>

            <div class="grid grid-cols-2 gap-3 mb-4">
                <div>
                    <label class="block text-xs font-semibold uppercase opacity-75 mb-1">Gender</label>
                    <select id="gender" onchange="runPrediction()" class="pbi-input w-full rounded-md px-2.5 py-1.5 text-sm">
                        <option value="0">0 - Female</option>
                        <option value="1" selected>1 - Male</option>
                        <option value="2">2 - Other</option>
                    </select>
                </div>
                <div>
                    <label class="block text-xs font-semibold uppercase opacity-75 mb-1">Category</label>
                    <select id="category" onchange="runPrediction()" class="pbi-input w-full rounded-md px-2.5 py-1.5 text-sm">
                        <option value="0">0 - OPEN</option>
                        <option value="1">1 - OBC</option>
                        <option value="2">2 - EWS</option>
                        <option value="3" selected>3 - SC</option>
                        <option value="4">4 - ST</option>
                        <option value="5">5 - NT-A/VJ</option>
                    </select>
                </div>
            </div>

            <div class="mb-4">
                <label class="block text-xs font-semibold uppercase opacity-75 mb-1">Seat Allotted</label>
                <select id="seat_allotted" onchange="runPrediction()" class="pbi-input w-full rounded-md px-3 py-1.5 text-sm">
                    <option value="0">0 - GOPENS</option>
                    <option value="1">1 - LOPENS</option>
                    <option value="2">2 - GOBCS</option>
                    <option value="3">3 - LOBCS</option>
                    <option value="4">4 - GSCS</option>
                    <option value="25" selected>25 - TFWS / CAP Seat</option>
                </select>
            </div>

            <div id="courseInputBox" class="mb-4">
                <label class="block text-xs font-semibold uppercase opacity-75 mb-1">Input Course</label>
                <select id="known_course" onchange="runPrediction()" class="pbi-input w-full rounded-md px-2.5 py-1.5 text-sm">
                    {% for cid, cname in course_options %}
                    <option value="{{ cid }}" {% if cid == 3 %}selected{% endif %}>{{ cid }} - {{ cname }}</option>
                    {% endfor %}
                </select>
            </div>

            <div id="clgInputBox" class="mb-4">
                <label class="block text-xs font-semibold uppercase opacity-75 mb-1">Input Institute</label>
                <select id="known_clg" onchange="runPrediction()" class="pbi-input w-full rounded-md px-2.5 py-1.5 text-sm">
                    {% for clgid, clgname in college_options %}
                    <option value="{{ clgid }}" {% if clgid == 2 %}selected{% endif %}>{{ clgid }} - {{ clgname }}</option>
                    {% endfor %}
                </select>
            </div>

            <button type="button" onclick="runPrediction()"
                class="w-full bg-[#F2C811] hover:brightness-95 text-black font-bold py-2.5 rounded-md shadow-sm text-sm transition cursor-pointer">
                ⚡ Run Live Prediction
            </button>
        </aside>

        <!-- RIGHT POWER BI REPORT CANVAS -->
        <main class="flex-1 p-6 space-y-6 overflow-y-auto">
            <!-- COMBINED COLLEGE + COURSE BANNER -->
            <div class="pbi-panel rounded-lg border p-4 shadow-sm flex flex-col md:flex-row md:items-center md:justify-between gap-2">
                <div>
                    <span class="text-[11px] font-bold uppercase tracking-wider opacity-65">Top Predicted College + Branch Match</span>
                    <h2 id="comboMatchTitle" class="text-base sm:text-lg font-extrabold mt-0.5">Loading match...</h2>
                </div>
                <span id="comboMatchBadge" class="text-xs font-semibold px-3 py-1 rounded-full bg-amber-100 text-amber-900 self-start md:self-center">
                    Two-Stage Inference
                </span>
            </div>

            <!-- KPI CARDS ROW -->
            <div class="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-5">
                <div class="pbi-card p-5">
                    <p class="text-xs font-bold uppercase opacity-65">Predicted Institute</p>
                    <p id="kpiClgName" class="text-lg font-extrabold mt-1 leading-snug">--</p>
                    <p id="kpiClgId" class="text-xs opacity-60 mt-1 font-mono">Class ID: --</p>
                </div>
                <div class="pbi-card pbi-card-teal p-5">
                    <p class="text-xs font-bold uppercase opacity-65">Predicted Course</p>
                    <p id="kpiCourseName" class="text-lg font-extrabold mt-1 leading-snug">--</p>
                    <p id="kpiCourseId" class="text-xs opacity-60 mt-1 font-mono">Class ID: --</p>
                </div>
                <div class="pbi-card pbi-card-coral p-5">
                    <p class="text-xs font-bold uppercase opacity-65">College Confidence</p>
                    <p id="kpiClgConf" class="text-3xl font-extrabold mt-1">--%</p>
                    <p class="text-xs opacity-60 mt-1">Top-1 Random Forest Probability</p>
                </div>
                <div class="pbi-card pbi-card-slate p-5">
                    <p class="text-xs font-bold uppercase opacity-65">Course Confidence</p>
                    <p id="kpiCourseConf" class="text-3xl font-extrabold mt-1">--%</p>
                    <p class="text-xs opacity-60 mt-1">Top-1 Random Forest Probability</p>
                </div>
            </div>

            <!-- CHARTS ROW 1: TOP RECOMMENDATIONS WITH NAMES -->
            <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
                <div class="pbi-panel p-5 rounded-lg shadow-sm border">
                    <div class="flex justify-between items-center mb-3">
                        <h3 class="text-sm font-bold">🏛️ Top 10 Institute Recommendations (%)</h3>
                        <span class="text-xs opacity-60">Named Institutes</span>
                    </div>
                    <div class="h-80"><canvas id="clgChart"></canvas></div>
                </div>
                <div class="pbi-panel p-5 rounded-lg shadow-sm border">
                    <div class="flex justify-between items-center mb-3">
                        <h3 class="text-sm font-bold">📚 Top 10 Course Recommendations (%)</h3>
                        <span class="text-xs opacity-60">Named Courses</span>
                    </div>
                    <div class="h-80"><canvas id="courseChart"></canvas></div>
                </div>
            </div>

            <!-- CHARTS ROW 2: FEATURE IMPORTANCE & NAMED MATCHES TABLE -->
            <div class="grid grid-cols-1 lg:grid-cols-3 gap-6">
                <div class="pbi-panel lg:col-span-2 p-5 rounded-lg shadow-sm border">
                    <h3 class="text-sm font-bold mb-3">🔍 Random Forest Feature Importance</h3>
                    <div class="h-64"><canvas id="fiChart"></canvas></div>
                </div>
                <div class="pbi-panel p-5 rounded-lg shadow-sm border overflow-x-auto">
                    <h3 class="text-sm font-bold mb-3">📋 Top Ranked Matches (With Names)</h3>
                    <table class="w-full text-left border-collapse text-xs">
                        <thead>
                            <tr class="border-b-2 border-[var(--border-subtle)] opacity-70 uppercase">
                                <th class="py-2">Rank</th>
                                <th class="py-2">Type</th>
                                <th class="py-2">Institute / Course</th>
                                <th class="py-2 text-right">Prob</th>
                            </tr>
                        </thead>
                        <tbody id="summaryTable" class="divide-y divide-[var(--border-subtle)]"></tbody>
                    </table>
                </div>
            </div>
        </main>
    </div>

    <script>
        const THEME_PALETTES = {
            pbi: { primary: '#F2C811', secondary: '#01B8AA', quaternary: '#374649', grid: 'rgba(0,0,0,0.08)', tick: '#323130' },
            ocean: { primary: '#00A8E8', secondary: '#007EA7', quaternary: '#1B4965', grid: 'rgba(15,41,66,0.08)', tick: '#0F2942' },
            emerald: { primary: '#10B981', secondary: '#0D9488', quaternary: '#1E3A34', grid: 'rgba(16,42,35,0.08)', tick: '#102A23' },
            midnight: { primary: '#F2C811', secondary: '#2DD4BF', quaternary: '#818CF8', grid: 'rgba(255,255,255,0.08)', tick: '#E2E8F0' }
        };

        let currentTheme = 'pbi';
        let clgChartInstance = null, courseChartInstance = null, fiChartInstance = null;

        function setTheme(themeName) {
            currentTheme = THEME_PALETTES[themeName] ? themeName : 'pbi';
            document.body.setAttribute('data-theme', currentTheme);
            document.querySelectorAll('.theme-pill').forEach(btn => {
                btn.classList.toggle('active', btn.dataset.t === currentTheme);
            });
            runPrediction();
        }

        function toggleInputs() {
            const mode = document.getElementById('mode').value;
            document.getElementById('courseInputBox').style.display = (mode === 'course') ? 'none' : 'block';
            document.getElementById('clgInputBox').style.display = (mode === 'college') ? 'none' : 'block';
        }

        function shortLabel(text, maxLen = 34) {
            if (!text) return '';
            return text.length > maxLen ? text.slice(0, maxLen - 1) + '…' : text;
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
            const pal = THEME_PALETTES[currentTheme];

            document.getElementById('comboMatchTitle').innerText = data.combo_match;
            document.getElementById('kpiClgName').innerText = data.pred_clg_name;
            document.getElementById('kpiClgId').innerText = 'Class ID: ' + data.pred_clg;
            document.getElementById('kpiCourseName').innerText = data.pred_course_name;
            document.getElementById('kpiCourseId').innerText = 'Class ID: ' + data.pred_course;
            document.getElementById('kpiClgConf').innerText = data.clg_conf;
            document.getElementById('kpiCourseConf').innerText = data.course_conf;

            const chartOpts = {
                indexAxis: 'y',
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        callbacks: {
                            title: (items) => {
                                const idx = items[0].dataIndex;
                                return items[0].dataset._fullNames[idx];
                            }
                        }
                    }
                },
                scales: {
                    x: { grid: { color: pal.grid }, ticks: { color: pal.tick } },
                    y: { grid: { display: false }, ticks: { color: pal.tick, font: { size: 11 } } }
                }
            };

            if (clgChartInstance) clgChartInstance.destroy();
            clgChartInstance = new Chart(document.getElementById('clgChart'), {
                type: 'bar',
                data: {
                    labels: data.top_clgs.map(x => shortLabel(x.name, 30)),
                    datasets: [{
                        label: 'Probability (%)',
                        data: data.top_clgs.map(x => x.prob),
                        _fullNames: data.top_clgs.map(x => `${x.name} (ID ${x.id})`),
                        backgroundColor: pal.secondary,
                        borderRadius: 4
                    }]
                },
                options: chartOpts
            });

            if (courseChartInstance) courseChartInstance.destroy();
            courseChartInstance = new Chart(document.getElementById('courseChart'), {
                type: 'bar',
                data: {
                    labels: data.top_courses.map(x => shortLabel(x.name, 30)),
                    datasets: [{
                        label: 'Probability (%)',
                        data: data.top_courses.map(x => x.prob),
                        _fullNames: data.top_courses.map(x => `${x.name} (ID ${x.id})`),
                        backgroundColor: pal.primary,
                        borderRadius: 4
                    }]
                },
                options: chartOpts
            });

            if (fiChartInstance) fiChartInstance.destroy();
            fiChartInstance = new Chart(document.getElementById('fiChart'), {
                type: 'bar',
                data: {
                    labels: data.feature_importance.labels,
                    datasets: [
                        { label: 'College Model', data: data.feature_importance.clg, backgroundColor: pal.secondary },
                        { label: 'Course Model', data: data.feature_importance.course, backgroundColor: pal.quaternary }
                    ]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { labels: { color: pal.tick } } },
                    scales: {
                        x: { grid: { color: pal.grid }, ticks: { color: pal.tick } },
                        y: { grid: { color: pal.grid }, ticks: { color: pal.tick } }
                    }
                }
            });

            const tbody = document.getElementById('summaryTable');
            tbody.innerHTML = '';
            data.top_clgs.slice(0, 4).forEach((item, idx) => {
                tbody.innerHTML += `<tr><td class="py-1.5 font-semibold">#${idx+1}</td><td class="py-1.5 opacity-75">College</td><td class="py-1.5 font-medium" title="${item.name}">${shortLabel(item.name, 26)}</td><td class="py-1.5 text-right font-bold">${item.prob}%</td></tr>`;
            });
            data.top_courses.slice(0, 4).forEach((item, idx) => {
                tbody.innerHTML += `<tr><td class="py-1.5 font-semibold">#${idx+1}</td><td class="py-1.5 opacity-75">Course</td><td class="py-1.5 font-medium" title="${item.name}">${shortLabel(item.name, 26)}</td><td class="py-1.5 text-right font-bold">${item.prob}%</td></tr>`;
            });
        }

        window.onload = () => { toggleInputs(); runPrediction(); };
    </script>
</body>
</html>
"""


def _predict_with_model(model, row_values, name_formatter):
    arr = np.asarray([row_values], dtype=float)
    pred_id = int(model.predict(arr)[0])
    probs = model.predict_proba(arr)[0]
    conf = f"{float(np.max(probs)) * 100:.1f}%"
    top_idx = np.argsort(probs)[::-1][:10]
    top_items = []
    for i in top_idx:
        cid = int(model.classes_[i])
        top_items.append({
            "id": cid,
            "name": name_formatter(cid),
            "prob": round(float(probs[i] * 100), 2),
        })
    return pred_id, name_formatter(pred_id), conf, top_items


@app.route("/")
def index():
    course_ids = sorted(set(DEFAULT_COURSE_NAMES.keys()) | set(int(c) for c in course_model.classes_))
    college_ids = sorted(set(DEFAULT_COLLEGE_NAMES.keys()) | set(int(c) for c in clg_model.classes_))
    course_options = [(cid, format_course_name(cid)) for cid in course_ids]
    college_options = [(clgid, format_college_name(clgid)) for clgid in college_ids]
    return render_template_string(
        HTML_TEMPLATE,
        course_options=course_options,
        college_options=college_options,
    )


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True) or {}
    mode = data.get("mode", "both")
    merit_no = float(data.get("merit_no", 12477))
    percentile = float(data.get("percentile", 72.7))
    gender = int(data.get("gender", 1))
    category = int(data.get("category", 3))
    seat_allotted = int(data.get("seat_allotted", 25))
    known_course = int(data.get("known_course", 3))
    known_clg = int(data.get("known_clg", 2))

    top_clgs, top_courses = [], []
    clg_conf, course_conf = "N/A", "N/A"
    pred_clg, pred_course = known_clg, known_course
    pred_clg_name = format_college_name(known_clg)
    pred_course_name = format_course_name(known_course)

    if mode == "course":
        course_row = [merit_no, percentile, gender, category, seat_allotted, known_clg]
        pred_course, pred_course_name, course_conf, top_courses = _predict_with_model(
            course_model, course_row, format_course_name
        )

    elif mode == "college":
        clg_row = [merit_no, percentile, gender, category, seat_allotted, known_course]
        pred_clg, pred_clg_name, clg_conf, top_clgs = _predict_with_model(
            clg_model, clg_row, format_college_name
        )

    else:
        course_row = [merit_no, percentile, gender, category, seat_allotted, known_clg]
        pred_course, pred_course_name, course_conf, top_courses = _predict_with_model(
            course_model, course_row, format_course_name
        )

        clg_row = [merit_no, percentile, gender, category, seat_allotted, pred_course]
        pred_clg, pred_clg_name, clg_conf, top_clgs = _predict_with_model(
            clg_model, clg_row, format_college_name
        )

    return jsonify({
        "pred_clg": pred_clg,
        "pred_clg_name": pred_clg_name,
        "pred_course": pred_course,
        "pred_course_name": pred_course_name,
        "combo_match": build_combo_label(pred_clg_name, pred_course_name),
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
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=True, host="0.0.0.0", port=port)
