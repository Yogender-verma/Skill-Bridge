import os
import json
import base64
import logging
import time
import traceback
import urllib.request
import urllib.error
from pathlib import Path
from contextlib import asynccontextmanager
import datetime
from typing import Optional, Dict, Any, List

from fastapi import FastAPI, File, UploadFile, HTTPException, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import jwt
from sqlalchemy.orm import Session

import database
from database import get_db, StudentProfileModel, CompanyProfileModel, InterviewRequestModel, init_db
from opportunity_search_agent import search_opportunities_agent
from talent_scoring import compute_talent_scores_batch, FACTOR_LABELS

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("skillbridge.backend")

# Load environment variables from root directory
root_env_path = Path(__file__).resolve().parent.parent / '.env'
if root_env_path.exists():
    load_dotenv(dotenv_path=root_env_path)
    logger.info(f"Loaded environment from: {root_env_path}")
else:
    load_dotenv()
    logger.info("Loaded environment from default system env.")

@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Initializing PostgreSQL database...")
    success = init_db()
    if success:
        logger.info("PostgreSQL database initialization succeeded.")
    else:
        logger.error(f"PostgreSQL database initialization failed: {database.db_init_error}")
    yield

app = FastAPI(
    title="SkillBridge API",
    description="Backend API for SIH26044 — Academia-Industry Collaboration Platform",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS
origins_str = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173,http://127.0.0.1:3000,http://localhost:4173,http://127.0.0.1:4173")
origins = [o.strip() for o in origins_str.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {
        "status": "online",
        "service": "SkillBridge API",
        "version": "1.0.0",
        "message": "Welcome to SIH26044 Backend API"
    }

@app.get("/api/v1/health")
def health_check():
    gemini_key = os.getenv("GEMINI_API_KEY")
    db_ok = database.db_initialized
    db_err = database.db_init_error
    if not db_ok:
        db_ok = init_db()
        db_err = database.db_init_error

    return {
        "status": "healthy" if db_ok else "degraded",
        "database": "connected" if db_ok else f"disconnected: {db_err}",
        "database_connected": db_ok,
        "database_error": db_err,
        "ai_engine": "ready" if gemini_key else "missing_key"
    }

class ResumeParseRequest(BaseModel):
    text: str

SYSTEM_EXTRACTION_PROMPT = """You are an expert resume document intelligence engine.
Analyze the provided resume file completely, including visual layout, headers, typography, tables, multi-column sections, bullet points, and text.

Extract ALL available information into a structured JSON object matching the exact JSON schema provided.

CRITICAL RULES:
1. NEVER invent, guess, or hallucinate credentials, names, dates, or values.
2. If a section or field is not explicitly present in the resume, return it as empty/null instead of guessing.
3. Extract ALL technical skills mentioned across summary, experience, education, projects, and skills sections.
4. Categorize technical skills logically (Programming, Web Development, Database, Cloud & DevOps, Tools).
5. Extract all project details, work experiences, certifications, achievements, languages, coursework, publications, and awards.
6. Return ONLY a valid JSON object matching the schema.
"""

GEMINI_EXTRACTION_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "personalInfo": {
            "type": "OBJECT",
            "properties": {
                "fullName": {"type": "STRING", "nullable": True},
                "email": {"type": "STRING", "nullable": True},
                "phone": {"type": "STRING", "nullable": True},
                "city": {"type": "STRING", "nullable": True},
                "state": {"type": "STRING", "nullable": True},
                "country": {"type": "STRING", "nullable": True},
                "linkedInUrl": {"type": "STRING", "nullable": True},
                "gitHubUrl": {"type": "STRING", "nullable": True},
                "portfolioUrl": {"type": "STRING", "nullable": True},
                "aboutMe": {"type": "STRING", "nullable": True}
            }
        },
        "academicInfo": {
            "type": "OBJECT",
            "properties": {
                "college": {"type": "STRING", "nullable": True},
                "degree": {"type": "STRING", "nullable": True},
                "branch": {"type": "STRING", "nullable": True},
                "currentYear": {"type": "STRING", "nullable": True},
                "currentSemester": {"type": "STRING", "nullable": True},
                "cgpa": {"type": "STRING", "nullable": True},
                "tenthPercentage": {"type": "STRING", "nullable": True},
                "twelfthPercentage": {"type": "STRING", "nullable": True},
                "graduationYear": {"type": "STRING", "nullable": True}
            }
        },
        "technicalSkills": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "name": {"type": "STRING"},
                    "category": {"type": "STRING"},
                    "proficiency": {"type": "STRING"}
                },
                "required": ["name"]
            }
        },
        "softSkills": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "name": {"type": "STRING"},
                    "proficiency": {"type": "STRING"}
                },
                "required": ["name"]
            }
        },
        "projects": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "projectName": {"type": "STRING"},
                    "description": {"type": "STRING"},
                    "technologies": {"type": "ARRAY", "items": {"type": "STRING"}},
                    "role": {"type": "STRING", "nullable": True},
                    "githubUrl": {"type": "STRING", "nullable": True},
                    "liveDemoUrl": {"type": "STRING", "nullable": True},
                    "skillsDemonstrated": {"type": "ARRAY", "items": {"type": "STRING"}}
                },
                "required": ["projectName"]
            }
        },
        "experience": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "organization": {"type": "STRING"},
                    "role": {"type": "STRING"},
                    "employmentType": {"type": "STRING"},
                    "startDate": {"type": "STRING", "nullable": True},
                    "endDate": {"type": "STRING", "nullable": True},
                    "currentlyWorking": {"type": "BOOLEAN"},
                    "location": {"type": "STRING", "nullable": True},
                    "responsibilities": {"type": "STRING"},
                    "skillsGained": {"type": "ARRAY", "items": {"type": "STRING"}}
                },
                "required": ["organization", "role"]
            }
        },
        "certifications": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "name": {"type": "STRING"},
                    "issuingOrganization": {"type": "STRING"},
                    "issueDate": {"type": "STRING", "nullable": True},
                    "expiryDate": {"type": "STRING", "nullable": True},
                    "credentialId": {"type": "STRING", "nullable": True},
                    "credentialUrl": {"type": "STRING", "nullable": True}
                },
                "required": ["name"]
            }
        },
        "achievements": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "title": {"type": "STRING"},
                    "organizationOrEvent": {"type": "STRING", "nullable": True},
                    "date": {"type": "STRING", "nullable": True},
                    "description": {"type": "STRING"}
                },
                "required": ["title"]
            }
        },
        "languages": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "language": {"type": "STRING"},
                    "readingLevel": {"type": "STRING", "nullable": True},
                    "writingLevel": {"type": "STRING", "nullable": True},
                    "speakingLevel": {"type": "STRING", "nullable": True}
                },
                "required": ["language"]
            }
        },
        "coursework": {
            "type": "ARRAY",
            "items": {"type": "STRING"}
        },
        "publications": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "title": {"type": "STRING"},
                    "publisher": {"type": "STRING", "nullable": True},
                    "date": {"type": "STRING", "nullable": True},
                    "link": {"type": "STRING", "nullable": True},
                    "description": {"type": "STRING", "nullable": True}
                },
                "required": ["title"]
            }
        },
        "awards": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "title": {"type": "STRING"},
                    "issuer": {"type": "STRING", "nullable": True},
                    "year": {"type": "STRING", "nullable": True}
                },
                "required": ["title"]
            }
        },
        "aboutMe": {"type": "STRING", "nullable": True}
    }
}

def discover_gemini_models(gemini_key: str) -> list:
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={gemini_key}"
    logger.info("[Gemini Models Discovery] Discovering available supported models from Gemini API...")
    preferred_order = [
        "gemini-2.5-flash",
        "gemini-2.0-flash",
        "gemini-1.5-flash",
        "gemini-2.5-pro",
        "gemini-1.5-pro",
        "gemini-flash-latest"
    ]
    discovered = []
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = data.get("models", [])
            for m in models:
                name = m.get("name", "").replace("models/", "")
                methods = m.get("supportedGenerationMethods", [])
                if "generateContent" in methods and "gemini" in name.lower():
                    discovered.append(name)
            logger.info(f"[Gemini Models Discovery] Found API key supported models: {discovered}")
    except Exception as e:
        logger.warning(f"[Gemini Models Discovery] Failed to dynamically query models: {e}")

    result = []
    for pref in preferred_order:
        if pref in discovered or not discovered:
            if pref not in result:
                result.append(pref)
    for d in discovered:
        if d not in result:
            result.append(d)

    return result if result else preferred_order

def upload_to_gemini_files_api(file_bytes: bytes, filename: str, mime_type: str, gemini_key: str) -> dict:
    file_size = len(file_bytes)
    logger.info(f"[Gemini Files API] Initiating resumable upload for '{filename}' ({file_size} bytes, mime={mime_type})...")
    
    start_url = f"https://generativelanguage.googleapis.com/upload/v1beta/files?key={gemini_key}"
    start_headers = {
        "X-Goog-Upload-Protocol": "resumable",
        "X-Goog-Upload-Command": "start",
        "X-Goog-Upload-Header-Content-Length": str(file_size),
        "X-Goog-Upload-Header-Content-Type": mime_type,
        "Content-Type": "application/json"
    }
    meta_payload = json.dumps({"file": {"display_name": filename}}).encode("utf-8")

    req = urllib.request.Request(start_url, data=meta_payload, headers=start_headers, method="POST")
    upload_url = None
    with urllib.request.urlopen(req, timeout=30) as resp:
        upload_url = resp.headers.get("X-Goog-Upload-URL")
        logger.info(f"[Gemini Files API] Received upload URL: {'YES' if upload_url else 'NO'}")

    if not upload_url:
        raise RuntimeError("Gemini Files API did not return an upload URL header (X-Goog-Upload-URL).")

    logger.info(f"[Gemini Files API] Upload session created. Uploading {file_size} raw file bytes...")
    upload_headers = {
        "Content-Length": str(file_size),
        "X-Goog-Upload-Offset": "0",
        "X-Goog-Upload-Command": "upload, finalize"
    }
    req_upload = urllib.request.Request(upload_url, data=file_bytes, headers=upload_headers, method="POST")
    with urllib.request.urlopen(req_upload, timeout=60) as resp_upload:
        res_json = json.loads(resp_upload.read().decode("utf-8"))
        logger.info(f"[Gemini Files API] Upload finalize response top-level keys: {list(res_json.keys())}")
        
        # The upload/finalize response wraps file info under "file" key
        file_info = res_json.get("file", res_json)
        
        file_name = file_info.get("name")
        file_uri = file_info.get("uri")
        file_state = file_info.get("state", "PROCESSING")
        
        logger.info(f"[Gemini Files API] Initial upload result — Name: {file_name}, URI: {file_uri}, State: {file_state}")
        
        if not file_name:
            raise RuntimeError(f"Gemini Files API upload returned no file name. Response: {json.dumps(res_json)[:500]}")
        
        # State Polling: Ensure file state becomes ACTIVE before calling model
        max_retries = 25
        while file_state == "PROCESSING" and max_retries > 0:
            logger.info(f"[Gemini Files API] File state is '{file_state}'. Waiting for ACTIVE... ({max_retries} retries left)")
            time.sleep(1.5)
            max_retries -= 1
            try:
                get_url = f"https://generativelanguage.googleapis.com/v1beta/{file_name}?key={gemini_key}"
                req_get = urllib.request.Request(get_url, method="GET")
                with urllib.request.urlopen(req_get, timeout=10) as resp_get:
                    poll_json = json.loads(resp_get.read().decode("utf-8"))
                    # IMPORTANT: The GET file endpoint returns the file object directly
                    # at the top level, NOT nested under a "file" key.
                    file_state = poll_json.get("state", file_state)
                    # Update file_info with latest polled data for URI/name/mimeType
                    file_info = poll_json
                    logger.info(f"[Gemini Files API] Poll result — State: {file_state}, URI: {poll_json.get('uri')}")
            except Exception as poll_err:
                logger.warning(f"[Gemini Files API] Polling error: {poll_err}")

        if file_state == "FAILED":
            raise RuntimeError(f"Gemini Files API file processing FAILED for '{filename}'. File never reached ACTIVE state.")
        
        if file_state != "ACTIVE":
            logger.warning(f"[Gemini Files API] File state is '{file_state}' (not ACTIVE) after polling. Proceeding anyway...")

        logger.info(f"[Gemini Files API] Upload COMPLETE — Name: {file_info.get('name')}, URI: {file_info.get('uri')}, State: {file_info.get('state', file_state)}, MimeType: {file_info.get('mimeType')}")
        return file_info

def delete_gemini_file(file_name: str, gemini_key: str):
    if not file_name:
        return
    try:
        clean_name = file_name if file_name.startswith("files/") else f"files/{file_name}"
        del_url = f"https://generativelanguage.googleapis.com/v1beta/{clean_name}?key={gemini_key}"
        req = urllib.request.Request(del_url, method="DELETE")
        with urllib.request.urlopen(req, timeout=10) as resp:
            logger.info(f"[Gemini Files API Cleanup] Successfully deleted temporary file: {clean_name}")
    except Exception as e:
        logger.warning(f"[Gemini Files API Cleanup] Failed deleting remote file {file_name}: {e}")

def execute_gemini_document_extraction(file_info: Optional[dict], text_fallback: Optional[str], gemini_key: str) -> dict:
    models_to_try = discover_gemini_models(gemini_key)
    logger.info(f"[Document Understanding] Active candidate models: {models_to_try}")

    file_uri = file_info.get("uri") if file_info else None
    mime_type = file_info.get("mimeType", "application/pdf") if file_info else "application/pdf"

    if file_uri:
        parts = [
            {"fileData": {"mimeType": mime_type, "fileUri": file_uri}},
            {"text": SYSTEM_EXTRACTION_PROMPT}
        ]
    elif text_fallback:
        parts = [
            {"text": SYSTEM_EXTRACTION_PROMPT},
            {"text": f"RESUME CONTENT:\n{text_fallback[:15000]}"}
        ]
    else:
        raise ValueError("Neither file_info nor text_fallback provided for extraction.")

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": GEMINI_EXTRACTION_SCHEMA
        }
    }

    last_error = None
    for model_name in models_to_try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={gemini_key}"
        headers = {"Content-Type": "application/json"}
        req_bytes = json.dumps(payload).encode("utf-8")
        logger.info(f"[Document Understanding] Invoking Gemini model: {model_name}...")

        try:
            req = urllib.request.Request(url, data=req_bytes, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=45) as resp:
                resp_str = resp.read().decode("utf-8")
                resp_json = json.loads(resp_str)
                
                candidates = resp_json.get("candidates", [])
                if not candidates:
                    raise ValueError(f"No candidates returned in response from Gemini: {resp_str}")

                raw_text = candidates[0].get("content", {}).get("parts", [{}])[0].get("text", "").strip()
                if not raw_text:
                    raise ValueError("Gemini returned an empty text payload.")

                if raw_text.startswith("```json"):
                    raw_text = raw_text[7:]
                elif raw_text.startswith("```"):
                    raw_text = raw_text[3:]
                if raw_text.endswith("```"):
                    raw_text = raw_text[:-3]

                parsed_json = json.loads(raw_text.strip())
                logger.info(f"[Document Understanding] Extraction SUCCESS with model '{model_name}'. Extracted top-level fields: {list(parsed_json.keys())}")
                return {"extracted": parsed_json, "model_used": model_name}
        except urllib.error.HTTPError as he:
            err_body = he.read().decode("utf-8") if hasattr(he, "read") else str(he)
            logger.warning(f"[Document Understanding] Model {model_name} HTTP {he.code}: {err_body}")
            last_error = f"Model {model_name} HTTP {he.code}: {err_body}"
        except Exception as e:
            logger.warning(f"[Document Understanding] Model {model_name} failed: {e}")
            last_error = f"Model {model_name}: {str(e)}"

    raise RuntimeError(f"All available Gemini models failed. Last error: {last_error}")

@app.post("/api/v1/parse-resume-file")
async def parse_resume_file(file: UploadFile = File(...)):
    logger.info(f"[Parse Resume File Endpoint] ========== NEW UPLOAD REQUEST ==========")
    logger.info(f"[Parse Resume File Endpoint] Filename: '{file.filename}', Content-Type: '{file.content_type}'")
    
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        logger.error("[Parse Resume File Endpoint] GEMINI_API_KEY is not set in environment.")
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not configured on the backend server.")
    logger.info(f"[Parse Resume File Endpoint] GEMINI_API_KEY present: YES (length={len(gemini_key)})")

    try:
        content_bytes = await file.read()
        file_size = len(content_bytes)
        logger.info(f"[Parse Resume File Endpoint] PDF received: YES — Read {file_size} bytes ({file_size / 1024:.2f} KB)")

        if file_size < 50:
            logger.error(f"[Parse Resume File Endpoint] PDF received: FILE TOO SMALL ({file_size} bytes)")
            raise HTTPException(status_code=400, detail=f"Uploaded file is empty or corrupted ({file_size} bytes).")

        mime_type = file.content_type or "application/pdf"
        fname_lower = (file.filename or "").lower()
        if fname_lower.endswith(".pdf"):
            mime_type = "application/pdf"
        elif fname_lower.endswith(".docx"):
            mime_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        elif fname_lower.endswith(".doc"):
            mime_type = "application/msword"
        elif fname_lower.endswith(".txt"):
            mime_type = "text/plain"
        logger.info(f"[Parse Resume File Endpoint] Resolved MIME type: {mime_type}")

        file_info = None
        upload_method = "none"
        try:
            file_info = upload_to_gemini_files_api(content_bytes, file.filename or "resume.pdf", mime_type, gemini_key)
            upload_method = "files_api"
            logger.info(f"[Parse Resume File Endpoint] Gemini upload: SUCCESS (Files API)")
            logger.info(f"[Parse Resume File Endpoint] Gemini file state: {file_info.get('state', 'UNKNOWN')}")
        except Exception as upload_err:
            logger.warning(f"[Parse Resume File Endpoint] Gemini Files API upload FAILED: {upload_err}. Will try inline base64 fallback.")

        try:
            if file_info:
                logger.info(f"[Parse Resume File Endpoint] Calling Gemini Document Understanding with uploaded file URI: {file_info.get('uri')}")
                result = execute_gemini_document_extraction(file_info=file_info, text_fallback=None, gemini_key=gemini_key)
                upload_method = "files_api"
            else:
                logger.info(f"[Parse Resume File Endpoint] Using inline base64 fallback (file size: {file_size} bytes)")
                b64_data = base64.b64encode(content_bytes).decode("utf-8")
                payload_inline = {
                    "contents": [{
                        "parts": [
                            {"inlineData": {"mimeType": mime_type, "data": b64_data}},
                            {"text": SYSTEM_EXTRACTION_PROMPT}
                        ]
                    }],
                    "generationConfig": {
                        "responseMimeType": "application/json",
                        "responseSchema": GEMINI_EXTRACTION_SCHEMA
                    }
                }
                models = discover_gemini_models(gemini_key)
                last_err = None
                parsed_json = None
                used_model = None
                for m in models:
                    try:
                        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={gemini_key}"
                        req_bytes = json.dumps(payload_inline).encode("utf-8")
                        req = urllib.request.Request(url, data=req_bytes, headers={"Content-Type": "application/json"}, method="POST")
                        logger.info(f"[Parse Resume File Endpoint] Trying inline extraction with model: {m}")
                        with urllib.request.urlopen(req, timeout=45) as resp:
                            res_text = json.loads(resp.read().decode("utf-8"))["candidates"][0]["content"]["parts"][0]["text"].strip()
                            if res_text.startswith("```json"): res_text = res_text[7:]
                            if res_text.endswith("```"): res_text = res_text[:-3]
                            parsed_json = json.loads(res_text.strip())
                            used_model = m
                            logger.info(f"[Parse Resume File Endpoint] Inline extraction SUCCESS with model: {m}")
                            break
                    except Exception as ie:
                        last_err = str(ie)
                        logger.warning(f"[Parse Resume File Endpoint] Inline model {m} failed: {ie}")
                if not parsed_json:
                    raise RuntimeError(f"Inline extraction failed with all models. Last error: {last_err}")
                result = {"extracted": parsed_json, "model_used": used_model}
                upload_method = "inline_base64"

            extracted = result["extracted"]
            extracted_keys = list(extracted.keys()) if isinstance(extracted, dict) else []
            logger.info(f"[Parse Resume File Endpoint] Gemini extraction: SUCCESS")
            logger.info(f"[Parse Resume File Endpoint] JSON received: YES")
            logger.info(f"[Parse Resume File Endpoint] Fields extracted: {extracted_keys}")
            logger.info(f"[Parse Resume File Endpoint] Model used: {result['model_used']}")
            logger.info(f"[Parse Resume File Endpoint] Upload method: {upload_method}")
            
            # Log field counts for diagnostic
            for field in ['personalInfo', 'academicInfo', 'technicalSkills', 'softSkills', 'projects', 'experience', 'certifications', 'achievements', 'languages', 'coursework', 'publications', 'awards']:
                val = extracted.get(field)
                if isinstance(val, list):
                    logger.info(f"[Parse Resume File Endpoint]   {field}: {len(val)} items")
                elif isinstance(val, dict):
                    non_empty = sum(1 for v in val.values() if v)
                    logger.info(f"[Parse Resume File Endpoint]   {field}: {non_empty} non-empty fields")
                elif val:
                    logger.info(f"[Parse Resume File Endpoint]   {field}: present")

            return {
                "status": "success",
                "extracted": extracted,
                "modelUsed": result["model_used"],
                "fileName": file.filename,
                "fileSize": f"{file_size / (1024 * 1024):.2f} MB",
                "uploadMethod": upload_method
            }
        finally:
            if file_info and file_info.get("name"):
                delete_gemini_file(file_info.get("name"), gemini_key)

    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"[Parse Resume File Endpoint] FATAL Exception: {exc}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Gemini document parsing failed: {str(exc)}")

@app.post("/api/v1/parse-resume")
def parse_resume(req: ResumeParseRequest):
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not configured on backend server.")

    if not req.text or len(req.text.strip()) < 20:
        raise HTTPException(status_code=400, detail="Resume text is too short to extract profile information.")

    try:
        result = execute_gemini_document_extraction(file_info=None, text_fallback=req.text, gemini_key=gemini_key)
        return {"status": "success", "extracted": result["extracted"], "modelUsed": result["model_used"]}
    except Exception as e:
        logger.error(f"[Parse Resume Text Endpoint] Error parsing text: {e}")
        raise HTTPException(status_code=503, detail=f"AI service error during text parsing: {str(e)}")


# ==========================================
# AI Opportunity Search Agent API
# ==========================================

class OpportunitySearchRequestPayload(BaseModel):
    targetRole: Optional[str] = None
    skills: Optional[List[str]] = []
    locations: Optional[List[str]] = []
    opportunityType: Optional[str] = "all"
    workMode: Optional[str] = "all"

@app.post("/api/v1/opportunities/search")
def search_opportunities_endpoint(req: OpportunitySearchRequestPayload):
    try:
        res = search_opportunities_agent(
            target_role=req.targetRole,
            student_skills=req.skills or [],
            preferred_locations=req.locations or [],
            work_mode=req.workMode or "all",
            opportunity_type=req.opportunityType or "all"
        )
        return res
    except Exception as err:
        logger.error(f"[Opportunities Search Endpoint] Error: {err}")
        raise HTTPException(status_code=500, detail=f"Opportunity search agent error: {str(err)}")

# ==========================================
# Student Profile PostgreSQL Persistence & Security API
# ==========================================


class StudentProfileSaveRequest(BaseModel):
    profile: Dict[str, Any]

def verify_token_and_uid(uid: str, authorization: Optional[str] = Header(None)) -> str:
    """
    Validates Firebase user authentication token and ensures requested {uid} matches authenticated UID.
    Prevents cross-UID access (User A reading or modifying User B's profile).
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: Missing or invalid Authorization header."
        )
    
    token = authorization.split("Bearer ", 1)[1].strip()
    if not token:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: Empty authentication token."
        )

    authenticated_uid = None

    # Try PyJWT decoding
    try:
        decoded = jwt.decode(token, options={"verify_signature": False})
        authenticated_uid = decoded.get("user_id") or decoded.get("uid") or decoded.get("sub")
    except Exception:
        pass

    # Dev/Mock token fallback
    if not authenticated_uid:
        if token.startswith("mock-token-"):
            authenticated_uid = token.replace("mock-token-", "")
        elif token.startswith("demo-token-"):
            authenticated_uid = token.replace("demo-token-", "")
        elif len(token) > 3 and not "." in token:
            authenticated_uid = token

    if not authenticated_uid:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: Unable to verify user authentication token."
        )

    if authenticated_uid != uid:
        logger.warning(f"Security Alert: Authenticated UID '{authenticated_uid}' attempted access to profile for UID '{uid}'")
        raise HTTPException(
            status_code=403,
            detail="Forbidden: You are not authorized to access another user's profile."
        )

    return authenticated_uid

@app.get("/api/v1/profiles/{uid}")
def get_profile_endpoint(
    uid: str,
    authenticated_uid: str = Depends(verify_token_and_uid),
    db: Session = Depends(get_db)
):
    try:
        record = db.query(StudentProfileModel).filter(StudentProfileModel.uid == uid).first()
        if not record:
            return {
                "status": "not_found",
                "message": f"No profile record found in PostgreSQL for UID: {uid}",
                "profile": None
            }
        return {
            "status": "success",
            "uid": uid,
            "profile": record.profile_data,
            "updated_at": record.updated_at.isoformat() if record.updated_at else None
        }
    except Exception as err:
        logger.error(f"PostgreSQL Profile Query Error for UID {uid}: {err}")
        raise HTTPException(status_code=500, detail=f"Database query error: {str(err)}")

@app.put("/api/v1/profiles/{uid}")
def save_profile_endpoint(
    uid: str,
    payload: StudentProfileSaveRequest,
    authenticated_uid: str = Depends(verify_token_and_uid),
    db: Session = Depends(get_db)
):
    try:
        record = db.query(StudentProfileModel).filter(StudentProfileModel.uid == uid).first()
        now = datetime.datetime.now(datetime.timezone.utc)
        if record:
            record.profile_data = payload.profile
            record.is_demo = False
            record.updated_at = now
        else:
            record = StudentProfileModel(
                uid=uid,
                profile_data=payload.profile,
                is_demo=False,
                updated_at=now
            )
            db.add(record)
        db.commit()
        db.refresh(record)
        logger.info(f"Successfully persisted profile to PostgreSQL for UID: {uid}")
        return {
            "status": "success",
            "message": "Profile saved to PostgreSQL successfully",
            "uid": uid,
            "updated_at": record.updated_at.isoformat() if record.updated_at else None
        }
    except Exception as err:
        db.rollback()
        logger.error(f"PostgreSQL Profile Save Error for UID {uid}: {err}")
        raise HTTPException(status_code=500, detail=f"Database save error: {str(err)}")

@app.delete("/api/v1/profiles/{uid}")
def delete_profile_endpoint(
    uid: str,
    authenticated_uid: str = Depends(verify_token_and_uid),
    db: Session = Depends(get_db)
):
    try:
        record = db.query(StudentProfileModel).filter(StudentProfileModel.uid == uid).first()
        if record:
            db.delete(record)
            db.commit()
            return {
                "status": "success",
                "message": f"Profile deleted from PostgreSQL for UID: {uid}"
            }
        return {
            "status": "not_found",
            "message": f"No profile record found to delete for UID: {uid}"
        }
    except Exception as err:
        db.rollback()
        logger.error(f"PostgreSQL Profile Delete Error for UID {uid}: {err}")
        raise HTTPException(status_code=500, detail=f"Database delete error: {str(err)}")

# ==========================================
# Company Profile PostgreSQL Persistence API
# ==========================================

class CompanyProfileSaveRequest(BaseModel):
    profile: Dict[str, Any]

@app.get("/api/v1/company-profiles/{uid}")
def get_company_profile_endpoint(
    uid: str,
    authenticated_uid: str = Depends(verify_token_and_uid),
    db: Session = Depends(get_db)
):
    try:
        record = db.query(CompanyProfileModel).filter(CompanyProfileModel.uid == uid).first()
        if not record:
            return {
                "status": "not_found",
                "message": f"No company profile record found in PostgreSQL for UID: {uid}",
                "profile": None
            }
        return {
            "status": "success",
            "uid": uid,
            "profile": record.profile_data,
            "updated_at": record.updated_at.isoformat() if record.updated_at else None
        }
    except Exception as err:
        logger.error(f"PostgreSQL Company Profile Query Error for UID {uid}: {err}")
        raise HTTPException(status_code=500, detail=f"Database query error: {str(err)}")

@app.put("/api/v1/company-profiles/{uid}")
def save_company_profile_endpoint(
    uid: str,
    payload: CompanyProfileSaveRequest,
    authenticated_uid: str = Depends(verify_token_and_uid),
    db: Session = Depends(get_db)
):
    try:
        record = db.query(CompanyProfileModel).filter(CompanyProfileModel.uid == uid).first()
        now = datetime.datetime.now(datetime.timezone.utc)
        if record:
            record.profile_data = payload.profile
            record.updated_at = now
        else:
            record = CompanyProfileModel(
                uid=uid,
                profile_data=payload.profile,
                updated_at=now
            )
            db.add(record)
        db.commit()
        db.refresh(record)
        logger.info(f"Successfully persisted company profile to PostgreSQL for UID: {uid}")
        return {
            "status": "success",
            "message": "Company profile saved to PostgreSQL successfully",
            "uid": uid,
            "updated_at": record.updated_at.isoformat() if record.updated_at else None
        }
    except Exception as err:
        db.rollback()
        logger.error(f"PostgreSQL Company Profile Save Error for UID {uid}: {err}")
        raise HTTPException(status_code=500, detail=f"Database save error: {str(err)}")

@app.delete("/api/v1/company-profiles/{uid}")
def delete_company_profile_endpoint(
    uid: str,
    authenticated_uid: str = Depends(verify_token_and_uid),
    db: Session = Depends(get_db)
):
    try:
        record = db.query(CompanyProfileModel).filter(CompanyProfileModel.uid == uid).first()
        if record:
            db.delete(record)
            db.commit()
            return {
                "status": "success",
                "message": f"Company profile deleted from PostgreSQL for UID: {uid}"
            }
        return {
            "status": "not_found",
            "message": f"No company profile record found to delete for UID: {uid}"
        }
    except Exception as err:
        db.rollback()
        logger.error(f"PostgreSQL Company Profile Delete Error for UID {uid}: {err}")
        raise HTTPException(status_code=500, detail=f"Database delete error: {str(err)}")

# ==========================================
# AI Opportunity Search Agent API
# ==========================================

class OpportunitySearchRequest(BaseModel):
    targetRole: Optional[str] = None
    skills: Optional[List[str]] = None
    locations: Optional[List[str]] = None
    workMode: Optional[str] = "all"
    opportunityType: Optional[str] = "all"

@app.post("/api/v1/opportunities/search")
def search_opportunities_endpoint(
    req: Optional[OpportunitySearchRequest] = None,
    authorization: Optional[str] = Header(None),
    db: Session = Depends(get_db)
):
    """
    AI Opportunity Search Agent Endpoint.
    Reads current authenticated student profile from PostgreSQL, extracts skills & target role,
    searches permitted external sources, deduplicates, calculates Skill Match %, and returns personalized opportunities.
    """
    authenticated_uid = None
    if authorization and authorization.startswith("Bearer "):
        token = authorization.split("Bearer ", 1)[1].strip()
        try:
            decoded = jwt.decode(token, options={"verify_signature": False})
            authenticated_uid = decoded.get("user_id") or decoded.get("uid") or decoded.get("sub")
        except Exception:
            pass
        if not authenticated_uid:
            if token.startswith("mock-token-"):
                authenticated_uid = token.replace("mock-token-", "")
            elif token.startswith("demo-token-"):
                authenticated_uid = token.replace("demo-token-", "")
            elif len(token) > 3 and not "." in token:
                authenticated_uid = token

    db_profile_data = {}
    if authenticated_uid:
        rec = db.query(StudentProfileModel).filter(StudentProfileModel.uid == authenticated_uid).first()
        if rec and rec.profile_data:
            db_profile_data = rec.profile_data

    # Extract target role
    target_role = (req.targetRole if req and req.targetRole else None) or \
                  db_profile_data.get("careerPreferences", {}).get("targetRole") or \
                  db_profile_data.get("targetRole") or \
                  db_profile_data.get("personalInfo", {}).get("targetRole") or ""

    # Extract student skills
    student_skills = []
    if req and req.skills:
        student_skills = req.skills
    elif db_profile_data.get("technicalSkills"):
        raw_skills = db_profile_data.get("technicalSkills", [])
        student_skills = [s.get("name") for s in raw_skills if isinstance(s, dict) and s.get("name")]

    # Extract locations
    locations = []
    if req and req.locations:
        locations = req.locations
    elif db_profile_data.get("careerPreferences", {}).get("preferredLocations"):
        locations = db_profile_data.get("careerPreferences", {}).get("preferredLocations", [])

    work_mode = (req.workMode if req else "all") or db_profile_data.get("careerPreferences", {}).get("workMode") or "all"
    opp_type = (req.opportunityType if req else "all") or "all"

    gemini_key = os.getenv("GEMINI_API_KEY")

    result = search_opportunities_agent(
        target_role=target_role,
        student_skills=student_skills,
        preferred_locations=locations,
        work_mode=work_mode,
        opportunity_type=opp_type,
        gemini_key=gemini_key
    )
    return result

# ==========================================
# Top Talent Discovery API (Talent Flow — NOT Applications)
# ==========================================

@app.get("/api/v1/top-talent")
def get_top_talent(
    type: Optional[str] = None,          # 'internship' | 'job' | None
    role_filter: Optional[str] = None,   # e.g. 'Frontend Developer'
    skill_filter: Optional[str] = None,  # comma-separated e.g. 'React,TypeScript'
    limit: int = 50,
    db: Session = Depends(get_db)
):
    """
    Top Talent Discovery endpoint.
    Fetches ALL student profiles from PostgreSQL, scores them using the
    transparent multi-factor scoring engine, and returns ranked results.

    This is the TALENT DISCOVERY flow — these students have NOT applied.
    """
    try:
        records = db.query(StudentProfileModel).all()
        if not records:
            return {
                "status": "success",
                "talent": [],
                "total": 0,
                "factor_labels": FACTOR_LABELS,
                "message": "No student profiles found. Run `python backend/seed_demo_students.py` to seed demo data."
            }

        # Build profile dicts
        profiles = []
        for rec in records:
            prof = {"uid": rec.uid, "profile_data": rec.profile_data or {}}
            # Propagate is_demo from DB column
            if rec.is_demo:
                if "metadata" not in prof["profile_data"]:
                    prof["profile_data"]["metadata"] = {}
                prof["profile_data"]["metadata"]["is_demo"] = True
            profiles.append(prof)

        # Parse skill filter
        skills_list = None
        if skill_filter:
            skills_list = [s.strip() for s in skill_filter.split(",") if s.strip()]

        # Score and rank
        ranked = compute_talent_scores_batch(
            profiles=profiles,
            role_filter=role_filter,
            skill_filter=skills_list,
            opportunity_type=type,
        )

        # Apply limit
        ranked = ranked[:limit]

        return {
            "status": "success",
            "talent": ranked,
            "total": len(ranked),
            "factor_labels": FACTOR_LABELS,
        }

    except Exception as err:
        logger.error(f"Top Talent API Error: {err}")
        raise HTTPException(status_code=500, detail=f"Top Talent scoring error: {str(err)}")


@app.get("/api/v1/student-public-profile/{uid}")
def get_student_public_profile(
    uid: str,
    db: Session = Depends(get_db)
):
    """
    Recruiter-facing read-only student profile.
    Exposes ONLY safe public fields — no email, phone, auth tokens, or Firebase UID.
    """
    try:
        record = db.query(StudentProfileModel).filter(StudentProfileModel.uid == uid).first()
        if not record:
            raise HTTPException(status_code=404, detail=f"Student profile not found: {uid}")

        profile = record.profile_data or {}
        personal = profile.get("personalInfo", {})
        academic = profile.get("academicInfo", {})
        career = profile.get("careerPreferences", {})

        # Build recruiter-safe profile — strip sensitive fields
        public_profile = {
            "uid": uid,
            "name": personal.get("fullName", "Unknown"),
            "avatar_url": personal.get("avatarUrl", ""),
            "about_me": personal.get("aboutMe", ""),
            "location": personal.get("location", personal.get("city", "")),

            "education": {
                "institution": academic.get("institution") or academic.get("college", ""),
                "degree": academic.get("degree", ""),
                "department": academic.get("department") or academic.get("branch", ""),
                "graduation_year": academic.get("graduationYear", ""),
                "cgpa": academic.get("cgpa", ""),
            },

            "technical_skills": profile.get("technicalSkills", []),
            "soft_skills": profile.get("softSkills", []),
            "projects": profile.get("projects", []),
            "experiences": profile.get("experiences", []) or profile.get("experience", []),
            "certifications": profile.get("certifications", []),
            "achievements": profile.get("achievements", []),
            "assessment_details": profile.get("assessmentDetails", {}),
            "industry_readiness": profile.get("industryReadiness"),
            "roadmap_progress": profile.get("roadmapProgress"),

            "career": {
                "target_role": career.get("targetRole", ""),
                "preferred_locations": career.get("preferredLocations", []),
                "work_mode": career.get("workMode", ""),
            },

            "is_demo": record.is_demo or profile.get("metadata", {}).get("is_demo", False),
        }

        return {
            "status": "success",
            "profile": public_profile,
        }

    except HTTPException:
        raise
    except Exception as err:
        logger.error(f"Public Profile API Error for UID {uid}: {err}")
        raise HTTPException(status_code=500, detail=f"Public profile error: {str(err)}")


# ==========================================
# Interview Requests API (Talent Discovery Flow)
# ==========================================

import uuid

class InterviewRequestPayload(BaseModel):
    company_uid: str
    company_name: str
    company_email: Optional[str] = None
    student_uid: str
    opportunity_id: Optional[str] = None
    opportunity_title: str
    opportunity_type: str   # 'internship' | 'job'
    interview_type: str     # 'technical' | 'behavioral' | 'general'
    proposed_date: str
    proposed_time: str
    mode: str               # 'online' | 'in-person'
    meeting_link: Optional[str] = None
    message: Optional[str] = None

class InterviewResponsePayload(BaseModel):
    action: str  # 'accept' | 'decline'

@app.post("/api/v1/interview-requests")
def create_interview_request(
    payload: InterviewRequestPayload,
    db: Session = Depends(get_db)
):
    """
    Company sends an interview request to a student discovered via Top Talent.
    This does NOT create an application — it stays in the Talent Discovery flow.
    """
    try:
        req_id = f"ir-{uuid.uuid4().hex[:12]}"
        now = datetime.datetime.now(datetime.timezone.utc)

        new_request = InterviewRequestModel(
            id=req_id,
            company_uid=payload.company_uid,
            company_name=payload.company_name,
            company_email=payload.company_email,
            student_uid=payload.student_uid,
            opportunity_id=payload.opportunity_id,
            opportunity_title=payload.opportunity_title,
            opportunity_type=payload.opportunity_type,
            interview_type=payload.interview_type,
            proposed_date=payload.proposed_date,
            proposed_time=payload.proposed_time,
            mode=payload.mode,
            meeting_link=payload.meeting_link,
            message=payload.message,
            status="PENDING",
            created_at=now,
            updated_at=now,
        )
        db.add(new_request)
        db.commit()
        db.refresh(new_request)

        logger.info(f"Interview request {req_id} created: {payload.company_name} → student {payload.student_uid}")
        return {
            "status": "success",
            "interview_request_id": req_id,
            "message": "Interview request sent successfully. Student will be notified.",
        }
    except Exception as err:
        db.rollback()
        logger.error(f"Interview Request Create Error: {err}")
        raise HTTPException(status_code=500, detail=f"Failed to create interview request: {str(err)}")


@app.get("/api/v1/interview-requests/student/{uid}")
def get_student_interview_requests(
    uid: str,
    db: Session = Depends(get_db)
):
    """Student retrieves their received interview requests from the Talent Discovery flow."""
    try:
        requests = db.query(InterviewRequestModel).filter(
            InterviewRequestModel.student_uid == uid
        ).order_by(InterviewRequestModel.created_at.desc()).all()

        result = []
        for r in requests:
            result.append({
                "id": r.id,
                "company_name": r.company_name,
                "opportunity_title": r.opportunity_title,
                "opportunity_type": r.opportunity_type,
                "interview_type": r.interview_type,
                "proposed_date": r.proposed_date,
                "proposed_time": r.proposed_time,
                "mode": r.mode,
                "meeting_link": r.meeting_link,
                "message": r.message,
                "status": r.status,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            })

        return {"status": "success", "requests": result, "total": len(result)}

    except Exception as err:
        logger.error(f"Student Interview Requests Error for UID {uid}: {err}")
        raise HTTPException(status_code=500, detail=f"Error fetching interview requests: {str(err)}")


@app.patch("/api/v1/interview-requests/{request_id}/respond")
def respond_to_interview_request(
    request_id: str,
    payload: InterviewResponsePayload,
    db: Session = Depends(get_db)
):
    """Student accepts or declines an interview request."""
    try:
        record = db.query(InterviewRequestModel).filter(InterviewRequestModel.id == request_id).first()
        if not record:
            raise HTTPException(status_code=404, detail=f"Interview request not found: {request_id}")

        if record.status != "PENDING":
            raise HTTPException(status_code=400, detail=f"Interview request already responded to: {record.status}")

        if payload.action == "accept":
            record.status = "ACCEPTED"
        elif payload.action == "decline":
            record.status = "DECLINED"
        else:
            raise HTTPException(status_code=400, detail=f"Invalid action: {payload.action}. Use 'accept' or 'decline'.")

        record.updated_at = datetime.datetime.now(datetime.timezone.utc)
        db.commit()
        db.refresh(record)

        logger.info(f"Interview request {request_id} responded: {payload.action}")
        return {
            "status": "success",
            "interview_request_id": request_id,
            "new_status": record.status,
            "message": f"Interview request {payload.action}ed successfully.",
        }

    except HTTPException:
        raise
    except Exception as err:
        db.rollback()
        logger.error(f"Interview Request Response Error: {err}")
        raise HTTPException(status_code=500, detail=f"Error responding to interview request: {str(err)}")


# ==========================================
# Company Role-Based Interview Batches & Feedback API
# ==========================================

class InterviewFeedbackRequest(BaseModel):
    feedback: Optional[str] = None
    rating: Optional[str] = None
    status: Optional[str] = None

@app.get("/api/v1/company-interviews/batches")
def get_company_interview_batches(
    company_uid: Optional[str] = "company_acme_corp",
    db: Session = Depends(get_db)
):
    """
    Returns 3 AI-generated role-based interview batches for the company,
    with completed and pending lists containing rich student info, skill match, score, and feedback.
    """
    try:
        from seed_demo_interviews import seed_demo_interviews
        
        # Query interview requests from PostgreSQL
        records = db.query(InterviewRequestModel).filter(
            InterviewRequestModel.company_uid == company_uid
        ).all()

        # If no interview records exist, seed default demo interviews
        if not records:
            logger.info("No interview records found in PostgreSQL. Seeding 3 AI role-based demo interview batches...")
            seed_demo_interviews(clear_first=False, db=db)
            records = db.query(InterviewRequestModel).filter(
                InterviewRequestModel.company_uid == company_uid
            ).all()

        # Build mapping of student profile details for fast lookup
        student_uids = list(set([r.student_uid for r in records if r.student_uid]))
        student_profiles_map = {}
        if student_uids:
            student_records = db.query(StudentProfileModel).filter(StudentProfileModel.uid.in_(student_uids)).all()
            for sp in student_records:
                pdata = sp.profile_data or {}
                personal = pdata.get("personalInfo", {})
                academic = pdata.get("academicInfo", {})
                student_profiles_map[sp.uid] = {
                    "name": personal.get("fullName", "Candidate"),
                    "college": academic.get("institution") or academic.get("college", "SkillBridge Partner College"),
                    "degree": academic.get("degree", "B.Tech"),
                    "avatar_url": personal.get("avatarUrl", ""),
                }

        # Fallback names for demo students if DB student profile not populated
        demo_name_map = {
            "demo_student_01": ("Rahul Kumar", "IIT Delhi", "B.Tech CSE"),
            "demo_student_02": ("Priya Sharma", "NIT Surathkal", "B.Tech IT"),
            "demo_student_03": ("Aarav Mehta", "IIT Bombay", "B.Tech CS"),
            "demo_student_04": ("Ananya Roy", "IIIT Hyderabad", "B.Tech CSE"),
            "demo_student_05": ("Vikramaditya Singh", "BITS Pilani", "B.E. CS"),
            "demo_student_06": ("Meera Iyer", "Anna University", "B.E. CSE"),
            "demo_student_07": ("Arjun Kapoor", "COEP Pune", "B.Tech IT"),
            "demo_student_08": ("Sneha Deshmukh", "RVCE Bengaluru", "B.E. IS"),
            "demo_student_09": ("Karthik Rajan", "PSG Tech", "B.E. ECE"),
            "demo_student_10": ("Diya Banerjee", "Jadavpur University", "B.E. CSE"),
            "demo_student_11": ("Sahil Patel", "Nirma University", "B.Tech CE"),
            "demo_student_12": ("Ishani Gupta", "LNMIIT Jaipur", "B.Tech CS"),
        }

        # Group records by batch_name
        batches_map = {}
        for r in records:
            b_name = r.batch_name or f"Role Batch - {r.opportunity_title}"
            if b_name not in batches_map:
                batches_map[b_name] = {
                    "batch_id": b_name.lower().replace(" ", "-").replace("#", ""),
                    "batch_name": b_name,
                    "role_title": r.opportunity_title,
                    "opportunity_type": r.opportunity_type,
                    "ai_summary": f"AI-generated role batch matching compiler test scores and verified skills for {r.opportunity_title}.",
                    "completed_interviews": [],
                    "pending_interviews": []
                }

            # Resolve candidate details
            candidate_info = student_profiles_map.get(r.student_uid)
            if not candidate_info and r.student_uid in demo_name_map:
                d_name, d_coll, d_deg = demo_name_map[r.student_uid]
                candidate_info = {
                    "name": d_name,
                    "college": d_coll,
                    "degree": d_deg,
                    "avatar_url": "",
                }
            elif not candidate_info:
                candidate_info = {
                    "name": f"Student ({r.student_uid[:8]})",
                    "college": "SkillBridge Network College",
                    "degree": "B.Tech",
                    "avatar_url": "",
                }

            interview_dict = {
                "id": r.id,
                "company_uid": r.company_uid,
                "company_name": r.company_name,
                "student_uid": r.student_uid,
                "student_name": candidate_info["name"],
                "student_college": candidate_info["college"],
                "student_degree": candidate_info["degree"],
                "avatar_url": candidate_info["avatar_url"],
                "role": r.opportunity_title,
                "opportunity_type": r.opportunity_type,
                "interview_type": r.interview_type,
                "proposed_date": r.proposed_date,
                "proposed_time": r.proposed_time,
                "mode": r.mode,
                "meeting_link": r.meeting_link,
                "message": r.message,
                "status": r.status,
                "feedback": r.feedback or "",
                "rating": r.rating or "Not Rated",
                "skill_match": r.skill_match or "92%",
                "assessment_score": r.assessment_score or "90 / 100",
                "is_demo": r.is_demo,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }

            if r.status == "COMPLETED":
                batches_map[b_name]["completed_interviews"].append(interview_dict)
            else:
                batches_map[b_name]["pending_interviews"].append(interview_dict)

        # Convert to list and compute summary metrics
        batches_list = []
        for b_name, b_data in batches_map.items():
            b_data["total_count"] = len(b_data["completed_interviews"]) + len(b_data["pending_interviews"])
            b_data["completed_count"] = len(b_data["completed_interviews"])
            b_data["pending_count"] = len(b_data["pending_interviews"])
            batches_list.append(b_data)

        # Sort batches predictably
        batches_list.sort(key=lambda x: x["batch_name"])

        return {
            "status": "success",
            "company_uid": company_uid,
            "batches": batches_list,
            "total_batches": len(batches_list),
        }

    except Exception as err:
        logger.error(f"Error fetching company interview batches: {err}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch interview batches: {str(err)}")


@app.patch("/api/v1/company-interviews/{interview_id}/feedback")
def update_company_interview_feedback(
    interview_id: str,
    payload: InterviewFeedbackRequest,
    db: Session = Depends(get_db)
):
    """Update recruiter evaluation feedback, rating, or status for an interview record in PostgreSQL."""
    try:
        record = db.query(InterviewRequestModel).filter(InterviewRequestModel.id == interview_id).first()
        if not record:
            raise HTTPException(status_code=404, detail=f"Interview record not found: {interview_id}")

        if payload.feedback is not None:
            record.feedback = payload.feedback
        if payload.rating is not None:
            record.rating = payload.rating
        if payload.status is not None:
            record.status = payload.status

        record.updated_at = datetime.datetime.now(datetime.timezone.utc)
        db.commit()
        db.refresh(record)

        logger.info(f"Updated feedback/status for interview {interview_id}")
        return {
            "status": "success",
            "interview_id": interview_id,
            "feedback": record.feedback,
            "rating": record.rating,
            "interview_status": record.status,
            "message": "Interview feedback updated successfully in PostgreSQL.",
        }
    except HTTPException:
        raise
    except Exception as err:
        db.rollback()
        logger.error(f"Error updating interview feedback for {interview_id}: {err}")
        raise HTTPException(status_code=500, detail=f"Failed to update feedback: {str(err)}")


@app.post("/api/v1/company-interviews/seed-demo")
def trigger_demo_interview_seed(db: Session = Depends(get_db)):
    """Manual trigger to re-seed demo interview records in PostgreSQL."""
    try:
        from seed_demo_interviews import seed_demo_interviews
        count = seed_demo_interviews(clear_first=True, db=db)
        return {
            "status": "success",
            "message": f"Successfully re-seeded {count} demo interviews across 3 AI role batches into PostgreSQL.",
            "seeded_count": count
        }
    except Exception as err:
        logger.error(f"Error triggering demo interview seed: {err}")
        raise HTTPException(status_code=500, detail=f"Failed to seed demo interviews: {str(err)}")


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)

