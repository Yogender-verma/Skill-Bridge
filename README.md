# 🎓 SkillBridge

> **AI-Powered Skill Readiness & Talent Acquisition Ecosystem**

SkillBridge is an end-to-end platform connecting students and employers. Built with a **FastAPI + PostgreSQL** backend and a **React 19 + Vite + TypeScript** frontend on a pure black glassmorphism theme, it delivers automated ATS resume extraction, AI talent scoring, personalized career roadmaps, and enterprise hiring workflows.

---

## ✨ Key Features

### 👨‍🎓 For Students
- **ATS Resume Parsing**: Automated PDF & DOCX resume extraction using Google Gemini AI models.
- **Skill Gap & Benchmark Analysis**: Real-time evaluation against target industry roles (Frontend, Full-Stack, Backend, DevOps, Data Science).
- **Career Roadmap & Coding Practice**: Personalized learning roadmaps, built-in code compiler/assessments, and an ATS-compatible resume generator.
- **Opportunity Discovery**: AI-assisted internship and job search matched against student skills and preferences.

### 🏢 For Enterprises & Recruiters
- **AI Talent Match Scoring**: Algorithmic evaluation matching candidate proficiencies, project output, and academic performance against job requirements.
- **Opportunity & Applicant Management**: Post internships or full-time roles, review ranked applicants, and inspect detailed candidate skill profiles.
- **Candidate Evaluation Portal**: Enterprise interview scheduling, live feedback modal, and candidate pipeline tracking.

---

## 🛠️ Technology Stack

| Domain | Technology |
| :--- | :--- |
| **Frontend Framework** | React 19, TypeScript, Vite 8 |
| **UI & Styling** | Tailwind CSS v4, CSS3, Lucide Icons, Black Glassmorphism UI |
| **Backend Framework** | FastAPI (Python 3.10+), Uvicorn |
| **Database & ORM** | PostgreSQL, SQLAlchemy |
| **AI & ML Integration** | Google Gemini API (Document Parsing & Opportunity Search) |
| **Authentication** | Firebase Authentication |
| **Testing & Linting** | Pytest, Oxlint |

---

## 🏗️ System Architecture

```mermaid
graph TD
    User([Student / Recruiter]) --> Frontend[React 19 + Vite + TS Frontend]
    Frontend --> Auth[Firebase Auth]
    Frontend --> API[FastAPI Backend API]
    API --> Scoring[AI Talent Scoring Engine]
    API --> Gemini[Google Gemini AI Service]
    API --> DB[(PostgreSQL Database)]
```

---

## 🚀 Getting Started

### Prerequisites
- **Node.js**: v18.0.0+
- **Python**: v3.10+
- **PostgreSQL**: v14+

### 1. Environment Setup
Copy the environment template and fill in your credentials:
```bash
cp .env.example .env
```

### 2. Backend Setup
```bash
cd backend
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
# Optional demo data seeding:
python seed_demo_students.py
python seed_demo_companies.py
python seed_demo_interviews.py

uvicorn main:app --reload --port 8000
```

### 3. Frontend Setup
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.

---

## 🧪 Testing & Verification

Run the automated backend test suite:
```bash
cd backend
pytest
```

Build and type-check the frontend:
```bash
cd frontend
npm run build
npm run lint
```

---

## 📄 License
This project is licensed under the MIT License.
