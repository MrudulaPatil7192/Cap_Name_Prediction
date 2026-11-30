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


def load_label_maps():
    course_map = dict(DEFAULT_COURSE_NAMES)
    college_map = dict(DEFAULT_COLLEGE_NAMES)

    mapping_json_path = os.path.join(BASE_DIR, "mappings.json")
    if os.path.exists(mapping_json_path):
        try:
            with open(mapping_json_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw.get("courses"), dict):
                course_map.update({int(k): str(v) for k, v in raw["courses"].items()})
            if isinstance(raw.get("colleges"), dict):
                college_map.update({int(k): str(v) for k, v in raw["colleges"].items()})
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

    return course_map, college_map


COURSE_MAP, COLLEGE_MAP = load_label_maps()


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
# 3. MODERN INTERACTIVE DASHBOARD (EXPLICIT SUBMIT MODE)
# ---------------------------------------------------------
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>MHT-CET Admission AI | Modern Analytics Studio</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet" />
    <style>
        :root {
            --bg-canvas: #F4F6FA;
            --bg-surface: #FFFFFF;
            --bg-sidebar: #FFFFFF;
            --text-main: #0F172A;
            --text-muted: #64748B;
            --border-subtle: #E2E8F0;
            --header-bg: linear-gradient(105deg, #0F172A 0%, #1E293B 55%, #0F172A 100%);
            --header-text: #FFFFFF;
            --accent-primary: #F59E0B;
            --accent-secondary: #0D9488;
            --accent-tertiary: #6366F1;
            --accent-quaternary: #334155;
            --glass-bg: rgba(255, 255, 255, 0.78);
        }

        body[data-theme="ocean"] {
            --bg-canvas: #EDF5FC;
            --bg-surface: #FFFFFF;
            --bg-sidebar: #F8FBFF;
            --text-main: #0B2545;
            --text-muted: #4A6FA5;
            --border-subtle: #D5E5F7;
            --header-bg: linear-gradient(105deg, #0B2545 0%, #134074 60%, #13315C 100%);
            --header-text: #FFFFFF;
            --accent-primary: #0EA5E9;
            --accent-secondary: #0284C7;
            --accent-tertiary: #38BDF8;
            --accent-quaternary: #1E3A8A;
        }

        body[data-theme="emerald"] {
            --bg-canvas: #EEF8F4;
            --bg-surface: #FFFFFF;
            --bg-sidebar: #F7FCFA;
            --text-main: #062C22;
            --text-muted: #426E60;
            --border-subtle: #C7E7DA;
            --header-bg: linear-gradient(105deg, #062C22 0%, #0F513E 60%, #114232 100%);
            --header-text: #FFFFFF;
            --accent-primary: #10B981;
            --accent-secondary: #059669;
            --accent-tertiary: #34D399;
            --accent-quaternary: #064E3B;
        }

        body[data-theme="midnight"] {
            --bg-canvas: #090D16;
            --bg-surface: #111827;
            --bg-sidebar: #0D1320;
            --text-main: #F8FAFC;
            --text-muted: #94A3B8;
            --border-subtle: #1E293B;
            --header-bg: linear-gradient(105deg, #05080F 0%, #111C33 60%, #172554 100%);
            --header-text: #F8FAFC;
            --accent-primary: #FBBF24;
            --accent-secondary: #2DD4BF;
            --accent-tertiary: #818CF8;
            --accent-quaternary: #64748B;
        }

        body {
            font-family: 'Plus Jakarta Sans', sans-serif;
            background-color: var(--bg-canvas);
            color: var(--text-main);
            transition: background-color 0.25s ease, color 0.25s ease;
        }
        .studio-topbar {
            background: var(--header-bg);
            color: var(--header-text);
            border-bottom: 3px solid var(--accent-primary);
        }
        .studio-sidebar {
            background-color: var(--bg-sidebar);
            border-color: var(--border-subtle);
        }
        .studio-card {
            background-color: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            box-shadow: 0 4px 18px -4px rgba(15, 23, 42, 0.07);
            transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
        }
        .studio-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 24px -6px rgba(15, 23, 42, 0.12);
        }
        .kpi-accent-gold { border-top: 4px solid var(--accent-primary); }
        .kpi-accent-teal { border-top: 4px solid var(--accent-secondary); }
        .studio-input {
            background-color: var(--bg-canvas);
            color: var(--text-main);
            border: 1px solid var(--border-subtle);
            transition: border-color 0.15s ease, box-shadow 0.15s ease;
        }
        .studio-input:focus {
            outline: none;
            border-color: var(--accent-primary);
            box-shadow: 0 0 0 3px color-mix(in srgb, var(--accent-primary) 22%, transparent);
        }
        .theme-pill.active {
            outline: 2px solid #FFFFFF;
            outline-offset: 2px;
            transform: scale(1.15);
        }
        .btn-primary-action {
            background: linear-gradient(135deg, var(--accent-primary) 0%, color-mix(in srgb, var(--accent-primary) 82%, #000000) 100%);
            color: #0F172A;
        }
        .btn-primary-action:hover {
            filter: brightness(1.04);
            transform: translateY(-1px);
        }
        input[type="range"] { accent-color: var(--accent-primary); }
    </style>
</head>
<body data-theme="pbi" class="min-h-screen flex flex-col">

    <!-- TOP HEADER -->
    <header class="studio-topbar px-6 py-4 flex flex-wrap items-center justify-between gap-4 shadow-lg">
        <div class="flex items-center space-x-3.5">
            <div class="bg-[#F59E0B] text-slate-950 font-extrabold px-3 py-1.5 rounded-lg text-sm tracking-wider shadow">
                CET AI
            </div>
            <div>
                <h1 class="text-lg sm:text-xl font-extrabold tracking-tight">MHT-CET College & Course Predictor</h1>
                <p class="text-xs opacity-75">Complete All Inputs & Click "Generate Recommendations" to Update Charts</p>
            </div>
        </div>

        <div class="flex flex-wrap items-center gap-3">
            <!-- Theme Switcher -->
            <div class="flex items-center space-x-2 bg-white/10 backdrop-blur px-3.5 py-1.5 rounded-full border border-white/15">
                <span class="text-[11px] font-bold uppercase tracking-wider opacity-85">Palette:</span>
                <button type="button" onclick="setTheme('pbi')" title="Amber & Teal"
                    class="theme-pill active w-4 h-4 rounded-full bg-[#F59E0B] cursor-pointer transition" data-t="pbi"></button>
                <button type="button" onclick="setTheme('ocean')" title="Deep Ocean"
                    class="theme-pill w-4 h-4 rounded-full bg-[#0EA5E9] cursor-pointer transition" data-t="ocean"></button>
                <button type="button" onclick="setTheme('emerald')" title="Emerald Mint"
                    class="theme-pill w-4 h-4 rounded-full bg-[#10B981] cursor-pointer transition" data-t="emerald"></button>
                <button type="button" onclick="setTheme('midnight')" title="Midnight Slate"
                    class="theme-pill w-4 h-4 rounded-full bg-[#818CF8] cursor-pointer transition" data-t="midnight"></button>
            </div>

            <span id="statusBadge" class="text-xs font-semibold bg-emerald-500/20 text-emerald-200 border border-emerald-400/30 px-3 py-1 rounded-full">
                ● Ready
            </span>
        </div>
    </header>

    <!-- MAIN WORKSPACE -->
    <div class="flex-1 flex flex-col lg:flex-row">
        <!-- LEFT INPUT FORM (DOES NOT AUTO-PREDICT ON CHANGE) -->
        <aside class="studio-sidebar w-full lg:w-88 xl:w-96 border-r p-5 sm:p-6 flex-shrink-0 space-y-4">
            <div class="flex items-center justify-between border-b border-[var(--border-subtle)] pb-3">
                <div>
                    <h2 class="text-sm font-extrabold uppercase tracking-wider">Candidate & CAP Inputs</h2>
                    <p id="pendingBanner" class="text-[11px] text-amber-600 font-semibold hidden mt-0.5">
                        Unsaved input changes — click Generate to update bars
                    </p>
                </div>
                <button type="button" onclick="resetDefaults()"
                    class="text-xs font-semibold px-2.5 py-1 rounded-md border border-[var(--border-subtle)] hover:opacity-80 cursor-pointer">
                    Reset
                </button>
            </div>

            <div>
                <label class="block text-xs font-bold uppercase tracking-wide opacity-75 mb-1.5">1. Prediction Mode</label>
                <select id="mode" onchange="onFormEdited(); toggleInputs();"
                    class="studio-input w-full rounded-xl px-3.5 py-2.5 text-sm font-semibold">
                    <option value="college" selected>Predict College for Selected Branch</option>
                    <option value="both">Two-Stage (Course ➔ College)</option>
                    <option value="course">Predict Course (Given College)</option>
                </select>
            </div>

            <div>
                <label class="block text-xs font-bold uppercase tracking-wide opacity-75 mb-1.5">2. Merit Number</label>
                <input type="number" id="merit_no" value="12477" min="1" max="300000" oninput="onFormEdited()"
                    placeholder="Enter your CAP Merit No"
                    class="studio-input w-full rounded-xl px-3.5 py-2 text-sm font-medium" />
            </div>

            <div class="p-3.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/60">
                <div class="flex justify-between items-center text-xs font-bold uppercase tracking-wide opacity-80 mb-1.5">
                    <span>3. MHT-CET Percentile</span>
                    <span id="pctVal" class="text-sm font-extrabold">72.70%</span>
                </div>
                <input type="range" id="percentile" min="0" max="100" step="0.05" value="72.70"
                    oninput="document.getElementById('pctVal').innerText = parseFloat(this.value).toFixed(2) + '%'; onFormEdited();"
                    class="w-full cursor-pointer" />
            </div>

            <div class="grid grid-cols-2 gap-3">
                <div>
                    <label class="block text-xs font-bold uppercase tracking-wide opacity-75 mb-1.5">4. Gender</label>
                    <select id="gender" onchange="onFormEdited()" class="studio-input w-full rounded-xl px-3 py-2 text-sm font-medium">
                        <option value="0">0 - Female</option>
                        <option value="1" selected>1 - Male</option>
                        <option value="2">2 - Other</option>
                    </select>
                </div>
                <div>
                    <label class="block text-xs font-bold uppercase tracking-wide opacity-75 mb-1.5">5. Category</label>
                    <select id="category" onchange="onFormEdited()" class="studio-input w-full rounded-xl px-3 py-2 text-sm font-medium">
                        <option value="0">0 - OPEN</option>
                        <option value="1">1 - OBC</option>
                        <option value="2">2 - EWS</option>
                        <option value="3" selected>3 - SC</option>
                        <option value="4">4 - ST</option>
                        <option value="5">5 - NT-A/VJ</option>
                    </select>
                </div>
            </div>

            <div>
                <label class="block text-xs font-bold uppercase tracking-wide opacity-75 mb-1.5">6. Seat Allotted Type</label>
                <select id="seat_allotted" onchange="onFormEdited()" class="studio-input w-full rounded-xl px-3.5 py-2 text-sm font-medium">
                    <option value="0">0 - GOPENS</option>
                    <option value="1">1 - LOPENS</option>
                    <option value="2">2 - GOBCS</option>
                    <option value="3">3 - LOBCS</option>
                    <option value="4">4 - GSCS</option>
                    <option value="25" selected>25 - TFWS / CAP Seat</option>
                </select>
            </div>

            <div id="courseInputBox">
                <label class="block text-xs font-bold uppercase tracking-wide opacity-75 mb-1.5">7. Branch / Course</label>
                <select id="known_course" onchange="onFormEdited()" class="studio-input w-full rounded-xl px-3 py-2 text-sm font-medium">
                    {% for cid, cname in course_options %}
                    <option value="{{ cid }}" {% if cid == 0 %}selected{% endif %}>{{ cid }} - {{ cname }}</option>
                    {% endfor %}
                </select>
            </div>

            <div id="clgInputBox">
                <label class="block text-xs font-bold uppercase tracking-wide opacity-75 mb-1.5">8. Preferred / Reference Institute</label>
                <select id="known_clg" onchange="onFormEdited()" class="studio-input w-full rounded-xl px-3 py-2 text-sm font-medium">
                    {% for clgid, clgname in college_options %}
                    <option value="{{ clgid }}" {% if clgid == 2 %}selected{% endif %}>{{ clgid }} - {{ clgname }}</option>
                    {% endfor %}
                </select>
            </div>

            <button id="predictBtn" type="button" onclick="runPrediction()"
                class="btn-primary-action w-full font-extrabold py-3 px-4 rounded-xl shadow-md text-sm tracking-wide transition cursor-pointer mt-2">
                🚀 Generate Recommendations
            </button>
        </aside>

        <!-- RIGHT ANALYTICS CANVAS -->
        <main class="flex-1 p-5 sm:p-7 space-y-6 overflow-y-auto">
            <!-- MATCH BANNER -->
            <div class="studio-card p-5 flex flex-col md:flex-row md:items-center md:justify-between gap-3">
                <div>
                    <span class="text-[11px] font-extrabold uppercase tracking-widest opacity-60">Recommended Institute & Branch Match</span>
                    <h2 id="comboMatchTitle" class="text-lg sm:text-xl font-extrabold mt-1">Click "Generate Recommendations" to view results</h2>
                </div>
                <span id="modeBadge" class="text-xs font-bold px-3.5 py-1.5 rounded-full bg-amber-500/15 text-amber-700 border border-amber-500/30 self-start md:self-center">
                    Awaiting Final Inputs
                </span>
            </div>

            <!-- 2 KPI CARDS -->
            <div class="grid grid-cols-1 md:grid-cols-2 gap-5">
                <div class="studio-card kpi-accent-gold p-5">
                    <p class="text-xs font-extrabold uppercase tracking-wider opacity-60">Predicted Institute</p>
                    <p id="kpiClgName" class="text-xl font-extrabold mt-1.5 leading-snug">--</p>
                    <p id="kpiClgId" class="text-xs opacity-60 mt-1.5 font-mono">Class ID: --</p>
                </div>
                <div class="studio-card kpi-accent-teal p-5">
                    <p class="text-xs font-extrabold uppercase tracking-wider opacity-60">Selected / Predicted Branch</p>
                    <p id="kpiCourseName" class="text-xl font-extrabold mt-1.5 leading-snug">--</p>
                    <p id="kpiCourseId" class="text-xs opacity-60 mt-1.5 font-mono">Class ID: --</p>
                </div>
            </div>

            <!-- RECOMMENDATION BAR CHARTS -->
            <div class="grid grid-cols-1 xl:grid-cols-2 gap-6">
                <div class="studio-card p-5">
                    <div class="flex justify-between items-center mb-3">
                        <h3 class="text-sm font-extrabold">🏛️ Top 10 Recommended Institutes (%)</h3>
                        <span class="text-xs font-medium opacity-60">Updated on Submit</span>
                    </div>
                    <div class="h-80"><canvas id="clgChart"></canvas></div>
                </div>
                <div class="studio-card p-5">
                    <div class="flex justify-between items-center mb-3">
                        <h3 class="text-sm font-extrabold">📚 Top 10 Recommended Branches (%)</h3>
                        <span class="text-xs font-medium opacity-60">Updated on Submit</span>
                    </div>
                    <div class="h-80"><canvas id="courseChart"></canvas></div>
                </div>
            </div>

            <!-- FEATURE IMPORTANCE & RANKED TABLE -->
            <div class="grid grid-cols-1 lg:grid-cols-3 gap-6">
                <div class="studio-card lg:col-span-2 p-5">
                    <h3 class="text-sm font-extrabold mb-3">🔍 Model Feature Importance</h3>
                    <div class="h-64"><canvas id="fiChart"></canvas></div>
                </div>
                <div class="studio-card p-5 overflow-x-auto">
                    <h3 class="text-sm font-extrabold mb-3">📋 Top Ranked Matches</h3>
                    <table class="w-full text-left border-collapse text-xs">
                        <thead>
                            <tr class="border-b-2 border-[var(--border-subtle)] opacity-70 uppercase">
                                <th class="py-2">Rank</th>
                                <th class="py-2">Type</th>
                                <th class="py-2">Name</th>
                                <th class="py-2 text-right">Share</th>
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
            pbi: { primary: '#F59E0B', secondary: '#0D9488', quaternary: '#334155', grid: 'rgba(15,23,42,0.07)', tick: '#1E293B' },
            ocean: { primary: '#0EA5E9', secondary: '#0284C7', quaternary: '#1E3A8A', grid: 'rgba(11,37,69,0.08)', tick: '#0B2545' },
            emerald: { primary: '#10B981', secondary: '#059669', quaternary: '#064E3B', grid: 'rgba(6,44,34,0.08)', tick: '#062C22' },
            midnight: { primary: '#FBBF24', secondary: '#2DD4BF', quaternary: '#818CF8', grid: 'rgba(248,250,252,0.08)', tick: '#E2E8F0' }
        };

        let currentTheme = 'pbi';
        let clgChartInstance = null, courseChartInstance = null, fiChartInstance = null;
        let lastSubmittedPayload = null;

        function currentFormPayload() {
            return {
                mode: document.getElementById('mode').value,
                merit_no: parseFloat(document.getElementById('merit_no').value) || 1,
                percentile: parseFloat(document.getElementById('percentile').value) || 0,
                gender: parseInt(document.getElementById('gender').value) || 0,
                category: parseInt(document.getElementById('category').value) || 0,
                seat_allotted: parseInt(document.getElementById('seat_allotted').value) || 0,
                known_course: parseInt(document.getElementById('known_course').value) || 0,
                known_clg: parseInt(document.getElementById('known_clg').value) || 0
            };
        }

        function onFormEdited() {
            document.getElementById('pendingBanner').classList.remove('hidden');
            const badge = document.getElementById('modeBadge');
            badge.innerText = 'Inputs Modified — Click Generate';
            badge.className = 'text-xs font-bold px-3.5 py-1.5 rounded-full bg-amber-500/20 text-amber-800 border border-amber-500/40 self-start md:self-center';
        }

        function setTheme(themeName) {
            currentTheme = THEME_PALETTES[themeName] ? themeName : 'pbi';
            document.body.setAttribute('data-theme', currentTheme);
            document.querySelectorAll('.theme-pill').forEach(btn => {
                btn.classList.toggle('active', btn.dataset.t === currentTheme);
            });
            if (lastSubmittedPayload) {
                renderFromPayload(lastSubmittedPayload);
            }
        }

        function toggleInputs() {
            const mode = document.getElementById('mode').value;
            document.getElementById('courseInputBox').style.display = (mode === 'course') ? 'none' : 'block';
            document.getElementById('clgInputBox').style.display = (mode === 'college') ? 'none' : 'block';
        }

        function resetDefaults() {
            document.getElementById('mode').value = 'college';
            document.getElementById('merit_no').value = '12477';
            document.getElementById('percentile').value = '72.70';
            document.getElementById('pctVal').innerText = '72.70%';
            document.getElementById('gender').value = '1';
            document.getElementById('category').value = '3';
            document.getElementById('seat_allotted').value = '25';
            document.getElementById('known_course').value = '0';
            document.getElementById('known_clg').value = '2';
            toggleInputs();
            runPrediction();
        }

        function shortLabel(text, maxLen = 30) {
            if (!text) return '';
            return text.length > maxLen ? text.slice(0, maxLen - 1) + '…' : text;
        }

        async function renderFromPayload(payload) {
            const btn = document.getElementById('predictBtn');
            btn.disabled = true;
            btn.innerText = '⏳ Computing Recommendations...';

            try {
                const res = await fetch('/api/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });
                const data = await res.json();
                const pal = THEME_PALETTES[currentTheme];

                document.getElementById('pendingBanner').classList.add('hidden');
                const badge = document.getElementById('modeBadge');
                badge.innerText = payload.mode === 'college' ? 'Selected Branch Locked' :
                                payload.mode === 'both' ? 'Two-Stage Inference' : 'Course Prediction Mode';
                badge.className = 'text-xs font-bold px-3.5 py-1.5 rounded-full bg-emerald-500/15 text-emerald-700 border border-emerald-500/30 self-start md:self-center';

                document.getElementById('comboMatchTitle').innerText = data.combo_match;
                document.getElementById('kpiClgName').innerText = data.pred_clg_name;
                document.getElementById('kpiClgId').innerText = 'Class ID: ' + data.pred_clg;
                document.getElementById('kpiCourseName').innerText = data.pred_course_name;
                document.getElementById('kpiCourseId').innerText = 'Class ID: ' + data.pred_course;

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
                        y: { grid: { display: false }, ticks: { color: pal.tick, font: { size: 11, weight: '600' } } }
                    }
                };

                if (clgChartInstance) clgChartInstance.destroy();
                clgChartInstance = new Chart(document.getElementById('clgChart'), {
                    type: 'bar',
                    data: {
                        labels: data.top_clgs.map(x => shortLabel(x.name, 28)),
                        datasets: [{
                            label: 'Probability (%)',
                            data: data.top_clgs.map(x => x.prob),
                            _fullNames: data.top_clgs.map(x => `${x.name} (ID ${x.id})`),
                            backgroundColor: pal.secondary,
                            borderRadius: 6
                        }]
                    },
                    options: chartOpts
                });

                if (courseChartInstance) courseChartInstance.destroy();
                courseChartInstance = new Chart(document.getElementById('courseChart'), {
                    type: 'bar',
                    data: {
                        labels: data.top_courses.map(x => shortLabel(x.name, 28)),
                        datasets: [{
                            label: 'Probability (%)',
                            data: data.top_courses.map(x => x.prob),
                            _fullNames: data.top_courses.map(x => `${x.name} (ID ${x.id})`),
                            backgroundColor: pal.primary,
                            borderRadius: 6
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
                            { label: 'College Model', data: data.feature_importance.clg, backgroundColor: pal.secondary, borderRadius: 4 },
                            { label: 'Course Model', data: data.feature_importance.course, backgroundColor: pal.quaternary, borderRadius: 4 }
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
                    tbody.innerHTML += `<tr><td class="py-2 font-bold">#${idx+1}</td><td class="py-2 opacity-75">College</td><td class="py-2 font-semibold" title="${item.name}">${shortLabel(item.name, 24)}</td><td class="py-2 text-right font-extrabold">${item.prob}%</td></tr>`;
                });
                data.top_courses.slice(0, 4).forEach((item, idx) => {
                    tbody.innerHTML += `<tr><td class="py-2 font-bold">#${idx+1}</td><td class="py-2 opacity-75">Course</td><td class="py-2 font-semibold" title="${item.name}">${shortLabel(item.name, 24)}</td><td class="py-2 text-right font-extrabold">${item.prob}%</td></tr>`;
                });
            } finally {
                btn.disabled = false;
                btn.innerText = '🚀 Generate Recommendations';
            }
        }

        async function runPrediction() {
            const payload = currentFormPayload();
            lastSubmittedPayload = payload;
            await renderFromPayload(payload);
        }

        window.onload = () => {
            toggleInputs();
            runPrediction();
        };
    </script>
</body>
</html>
"""


def _predict_with_model(model, row_values, name_formatter):
    arr = np.asarray([row_values], dtype=float)
    pred_id = int(model.predict(arr)[0])
    probs = model.predict_proba(arr)[0]
    top_idx = np.argsort(probs)[::-1][:10]
    top_items = []
    for i in top_idx:
        cid = int(model.classes_[i])
        top_items.append({
            "id": cid,
            "name": name_formatter(cid),
            "prob": round(float(probs[i] * 100), 2),
        })
    return pred_id, name_formatter(pred_id), top_items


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
    mode = data.get("mode", "college")
    merit_no = float(data.get("merit_no", 12477))
    percentile = float(data.get("percentile", 72.7))
    gender = int(data.get("gender", 1))
    category = int(data.get("category", 3))
    seat_allotted = int(data.get("seat_allotted", 25))
    known_course = int(data.get("known_course", 0))
    known_clg = int(data.get("known_clg", 2))

    top_clgs, top_courses = [], []
    pred_clg, pred_course = known_clg, known_course
    pred_clg_name = format_college_name(known_clg)
    pred_course_name = format_course_name(known_course)

    if mode == "course":
        course_row = [merit_no, percentile, gender, category, seat_allotted, known_clg]
        pred_course, pred_course_name, top_courses = _predict_with_model(
            course_model, course_row, format_course_name
        )

    elif mode == "college":
        clg_row = [merit_no, percentile, gender, category, seat_allotted, known_course]
        pred_clg, pred_clg_name, top_clgs = _predict_with_model(
            clg_model, clg_row, format_college_name
        )
        course_row = [merit_no, percentile, gender, category, seat_allotted, pred_clg]
        _, _, top_courses = _predict_with_model(
            course_model, course_row, format_course_name
        )

    else:
        course_row = [merit_no, percentile, gender, category, seat_allotted, known_clg]
        pred_course, pred_course_name, top_courses = _predict_with_model(
            course_model, course_row, format_course_name
        )

        clg_row = [merit_no, percentile, gender, category, seat_allotted, pred_course]
        pred_clg, pred_clg_name, top_clgs = _predict_with_model(
            clg_model, clg_row, format_college_name
        )

    return jsonify({
        "pred_clg": pred_clg,
        "pred_clg_name": pred_clg_name,
        "pred_course": pred_course,
        "pred_course_name": pred_course_name,
        "combo_match": build_combo_label(pred_clg_name, pred_course_name),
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
