import logging
import os
import re
import shutil
import sqlite3
import smtplib
import ssl
import tempfile
import json
from copy import deepcopy
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from threading import Lock
from typing import Any, Iterable
from urllib.parse import urlparse
from urllib.request import Request as UrlRequest
from urllib.request import urlopen
from uuid import uuid4

import fitz
import numpy as np
import pytesseract
import torch
import torch.nn.functional as F
from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from PIL import Image
from starlette.concurrency import run_in_threadpool
from transformers import AutoModel, AutoTokenizer

load_dotenv()

try:
    import fcntl  # type: ignore
except ImportError:  # pragma: no cover
    fcntl = None

try:
    import msvcrt  # type: ignore
except ImportError:  # pragma: no cover
    msvcrt = None


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_ROOT = Path(
    os.getenv(
        "UPLOAD_ROOT",
        str(Path(tempfile.gettempdir()) / "ai_resume_ranking_uploads"),
    )
)
SAVED_RESUME_DIR = BASE_DIR / "resumes"
AUTO_RESUME_DIR = BASE_DIR / "auto_resumes"
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
MAX_UPLOAD_FILES = int(os.getenv("MAX_UPLOAD_FILES", "20"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_TEXT_CHARS = int(os.getenv("MAX_TEXT_CHARS", "20000"))
SHORTLIST_MIN_SCORE = float(os.getenv("SHORTLIST_MIN_SCORE", "0.6"))
SHORTLIST_LIMIT = int(os.getenv("SHORTLIST_LIMIT", "5"))
MATCH_SCORE_WEIGHT = float(os.getenv("MATCH_SCORE_WEIGHT", "0.75"))
INTEREST_SCORE_WEIGHT = float(os.getenv("INTEREST_SCORE_WEIGHT", "0.25"))
SMTP_HOST = os.getenv("SMTP_HOST", "").strip()
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USERNAME = os.getenv("SMTP_USERNAME", "").strip()
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "").strip()
SMTP_FROM_EMAIL = os.getenv("SMTP_FROM_EMAIL", SMTP_USERNAME).strip()
SMTP_USE_TLS = os.getenv("SMTP_USE_TLS", "true").strip().lower() == "true"
DEFAULT_CONNECTOR_ID = "default_auto_resumes"
SUPPORTED_CONNECTOR_TYPES = {"auto_resumes", "local_folder", "url_list"}
STATE_DB_PATH = Path(os.getenv("STATE_DB_PATH", str(BASE_DIR / "data" / "state.db")))
ENABLE_SCHEDULER = os.getenv("ENABLE_SCHEDULER", "true").strip().lower() == "true"
PRELOAD_EMBEDDING_MODEL = os.getenv("PRELOAD_EMBEDDING_MODEL", "true").strip().lower() == "true"
SCHEDULER_LOCK_PATH = Path(os.getenv("SCHEDULER_LOCK_PATH", str(BASE_DIR / ".scheduler.lock")))
STATE_SYNC_INTERVAL_SECONDS = int(os.getenv("STATE_SYNC_INTERVAL_SECONDS", "20"))
LLM_BACKEND = os.getenv("LLM_BACKEND", "none").strip().lower()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip().rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b").strip()
OLLAMA_TIMEOUT_SECONDS = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "45"))
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_BASE_URL = os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com").strip().rstrip("/")
GEMINI_API_VERSION = os.getenv("GEMINI_API_VERSION", "v1beta").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
GEMINI_TIMEOUT_SECONDS = int(os.getenv("GEMINI_TIMEOUT_SECONDS", "45"))
LLM_MAX_RESUME_CHARS = int(os.getenv("LLM_MAX_RESUME_CHARS", "1600"))
LLM_INSIGHTS_MAX_CANDIDATES = int(os.getenv("LLM_INSIGHTS_MAX_CANDIDATES", "8"))
LLM_SCORE_ADJUSTMENT_ENABLED = os.getenv("LLM_SCORE_ADJUSTMENT_ENABLED", "false").strip().lower() == "true"
LLM_SCORE_ADJUSTMENT_MAX = float(os.getenv("LLM_SCORE_ADJUSTMENT_MAX", "0.05"))
LLM_ENABLED = (LLM_BACKEND == "ollama") or (LLM_BACKEND == "gemini" and bool(GEMINI_API_KEY))
AGENT_MIN_SHORTLIST_TARGET = int(os.getenv("AGENT_MIN_SHORTLIST_TARGET", "3"))
AGENT_MIN_ACCEPTABLE_TOP_SCORE = float(os.getenv("AGENT_MIN_ACCEPTABLE_TOP_SCORE", "0.68"))
AGENT_MAX_SOURCE_ITERATIONS = int(os.getenv("AGENT_MAX_SOURCE_ITERATIONS", "2"))
MANUAL_REVIEW_MINUTES_PER_RESUME = float(os.getenv("MANUAL_REVIEW_MINUTES_PER_RESUME", "3.0"))
AUTOMATED_REVIEW_MINUTES_PER_RESUME = float(os.getenv("AUTOMATED_REVIEW_MINUTES_PER_RESUME", "0.35"))
MANUAL_COST_PER_RESUME_USD = float(os.getenv("MANUAL_COST_PER_RESUME_USD", "1.20"))
AUTOMATED_COST_PER_RUN_USD = float(os.getenv("AUTOMATED_COST_PER_RUN_USD", "0.20"))

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("resume-ranker")


def configure_tesseract() -> None:
    configured_cmd = os.getenv("TESSERACT_CMD")
    default_windows_cmd = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")

    if configured_cmd:
        pytesseract.pytesseract.tesseract_cmd = configured_cmd
    elif default_windows_cmd.exists():
        pytesseract.pytesseract.tesseract_cmd = str(default_windows_cmd)


configure_tesseract()

app = FastAPI(title="AI Resume Ranker")

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "http://127.0.0.1:8000,http://localhost:8000,http://127.0.0.1:5500,http://localhost:5500",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

_tokenizer = None
_model = None
_model_lock = Lock()

SKILLS_DB = {
    "python": ["python"],
    "sql": ["sql", "mysql", "postgresql", "postgres", "database"],
    "machine learning": ["machine learning", "ml", "artificial intelligence"],
    "deep learning": ["deep learning"],
    "nlp": ["nlp", "natural language processing"],
    "computer vision": ["computer vision"],
    "backend": ["backend", "back end", "server-side", "server side", "rest api", "api"],
    "fastapi": ["fastapi"],
    "flask": ["flask"],
    "django": ["django"],
    "node.js": ["node.js", "nodejs", "node"],
    "express": ["express", "express.js"],
    "frontend": ["frontend", "front end", "ui"],
    "react": ["react", "react.js", "reactjs"],
    "angular": ["angular"],
    "javascript": ["javascript", "js"],
    "html": ["html"],
    "css": ["css"],
    "aws": ["aws", "amazon web services"],
    "azure": ["azure"],
    "gcp": ["gcp", "google cloud"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "ci/cd": ["ci/cd", "cicd", "github actions"],
    "git": ["git", "github"],
    "linux": ["linux"],
}

RELATED_SKILLS = {
    "backend": {"fastapi", "flask", "django", "node.js", "express"},
    "frontend": {"react", "angular", "javascript", "html", "css"},
    "machine learning": {"deep learning", "nlp", "computer vision"},
}


class JobRequest(BaseModel):
    job_description: str
    connector_id: str | None = None
    notify_email: str | None = None
    email_note: str | None = None


class ScheduledJobRequest(BaseModel):
    job_description: str
    run_at: datetime
    connector_id: str | None = None
    notify_email: str | None = None
    email_note: str | None = None


class ConnectorRequest(BaseModel):
    name: str
    connector_type: str
    config: dict[str, Any] | None = None


class AutomationRequest(BaseModel):
    job_description: str
    connector_id: str | None = None
    run_at: datetime | None = None
    interval_minutes: int | None = None
    notify_email: str | None = None
    email_note: str | None = None
    name: str | None = None


JOBS: dict[str, dict] = {}
JOBS_LOCK = Lock()
CONNECTORS: dict[str, dict] = {}
CONNECTORS_LOCK = Lock()
AUTOMATIONS: dict[str, dict] = {}
AUTOMATIONS_LOCK = Lock()
DB_LOCK = Lock()
JOB_SCHEDULER = BackgroundScheduler(timezone=timezone.utc)
SCHEDULER_LOCK_HANDLE = None
SCHEDULER_IS_LEADER = False


def public_job_record(job: dict) -> dict:
    return {key: deepcopy(value) for key, value in job.items() if not key.startswith("_")}


def normalize_run_at(run_at: datetime) -> datetime:
    if run_at.tzinfo is None:
        local_timezone = datetime.now().astimezone().tzinfo
        run_at = run_at.replace(tzinfo=local_timezone)

    return run_at.astimezone(timezone.utc)


def parse_run_at(value: str | datetime | None) -> datetime:
    if value is None or str(value).strip() == "":
        return datetime.now(timezone.utc)

    if isinstance(value, datetime):
        return normalize_run_at(value)

    raw_value = str(value).strip()

    if raw_value.endswith("Z"):
        raw_value = f"{raw_value[:-1]}+00:00"

    try:
        return normalize_run_at(datetime.fromisoformat(raw_value))
    except ValueError:
        raise HTTPException(status_code=400, detail="run_at must be a valid ISO datetime string.")


def normalize_notify_email(value: str | None) -> str | None:
    if not value:
        return None

    normalized = value.strip().lower()
    if not normalized:
        return None

    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", normalized):
        raise HTTPException(status_code=400, detail="notify_email must be a valid email address.")

    return normalized


def normalize_connector_id(value: str | None) -> str | None:
    if not value:
        return None

    normalized = str(value).strip()
    if not normalized:
        return None

    if not re.fullmatch(r"[A-Za-z0-9._-]{3,80}", normalized):
        raise HTTPException(
            status_code=400,
            detail="connector_id must contain only letters, numbers, dot, underscore, or hyphen.",
        )

    return normalized


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_state_db() -> None:
    STATE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with DB_LOCK:
        with sqlite3.connect(STATE_DB_PATH) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS connectors (
                    connector_id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS automations (
                    automation_id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()


def upsert_state_record(table: str, id_column: str, record_id: str, payload: dict) -> None:
    serialized = json.dumps(payload, ensure_ascii=True)

    with DB_LOCK:
        with sqlite3.connect(STATE_DB_PATH) as conn:
            conn.execute(
                f"""
                INSERT INTO {table} ({id_column}, payload, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT({id_column}) DO UPDATE SET
                    payload = excluded.payload,
                    updated_at = excluded.updated_at
                """,
                (record_id, serialized, now_utc_iso()),
            )
            conn.commit()


def delete_state_record(table: str, id_column: str, record_id: str) -> None:
    with DB_LOCK:
        with sqlite3.connect(STATE_DB_PATH) as conn:
            conn.execute(f"DELETE FROM {table} WHERE {id_column} = ?", (record_id,))
            conn.commit()


def read_state_records(table: str, id_column: str) -> dict[str, dict]:
    records: dict[str, dict] = {}

    with DB_LOCK:
        with sqlite3.connect(STATE_DB_PATH) as conn:
            cursor = conn.execute(f"SELECT {id_column}, payload FROM {table}")
            rows = cursor.fetchall()

    for record_id, payload in rows:
        try:
            records[str(record_id)] = json.loads(payload)
        except Exception:
            logger.exception("Skipping corrupt state record in %s for id=%s.", table, record_id)

    return records


def save_job_state(job_id: str) -> None:
    with JOBS_LOCK:
        job = deepcopy(JOBS.get(job_id))

    if job is None:
        return

    upsert_state_record("jobs", "job_id", job_id, job)


def save_connector_state(connector_id: str) -> None:
    with CONNECTORS_LOCK:
        connector = deepcopy(CONNECTORS.get(connector_id))

    if connector is None:
        return

    upsert_state_record("connectors", "connector_id", connector_id, connector)


def save_automation_state(automation_id: str) -> None:
    with AUTOMATIONS_LOCK:
        automation = deepcopy(AUTOMATIONS.get(automation_id))

    if automation is None:
        return

    upsert_state_record("automations", "automation_id", automation_id, automation)


def load_state_from_db() -> None:
    init_state_db()
    persisted_jobs = read_state_records("jobs", "job_id")
    persisted_connectors = read_state_records("connectors", "connector_id")
    persisted_automations = read_state_records("automations", "automation_id")

    with JOBS_LOCK:
        JOBS.clear()
        JOBS.update(persisted_jobs)

    with CONNECTORS_LOCK:
        CONNECTORS.clear()
        CONNECTORS.update(persisted_connectors)

    with AUTOMATIONS_LOCK:
        AUTOMATIONS.clear()
        AUTOMATIONS.update(persisted_automations)

    ensure_default_connector()


def acquire_scheduler_lock() -> bool:
    global SCHEDULER_LOCK_HANDLE

    SCHEDULER_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock_file = open(SCHEDULER_LOCK_PATH, "a+", encoding="utf-8")

    try:
        if os.name == "nt" and msvcrt is not None:
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
        elif fcntl is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            logger.warning("No platform lock module available; scheduler lock cannot be enforced.")
    except OSError:
        lock_file.close()
        return False

    SCHEDULER_LOCK_HANDLE = lock_file
    return True


def release_scheduler_lock() -> None:
    global SCHEDULER_LOCK_HANDLE

    if SCHEDULER_LOCK_HANDLE is None:
        return

    try:
        if os.name == "nt" and msvcrt is not None:
            SCHEDULER_LOCK_HANDLE.seek(0)
            msvcrt.locking(SCHEDULER_LOCK_HANDLE.fileno(), msvcrt.LK_UNLCK, 1)
        elif fcntl is not None:
            fcntl.flock(SCHEDULER_LOCK_HANDLE.fileno(), fcntl.LOCK_UN)
    except OSError:
        logger.debug("Could not release scheduler lock cleanly.")
    finally:
        SCHEDULER_LOCK_HANDLE.close()
        SCHEDULER_LOCK_HANDLE = None


def restore_scheduled_jobs() -> None:
    if not JOB_SCHEDULER.running:
        return

    now = datetime.now(timezone.utc)

    with JOBS_LOCK:
        jobs_snapshot = deepcopy(JOBS)

    for job_id, job in jobs_snapshot.items():
        if job.get("status") != "scheduled":
            continue

        try:
            run_at = parse_run_at(job.get("run_at"))
        except HTTPException:
            run_at = now

        if run_at < now:
            run_at = now

        schedule_job_execution(job_id, run_at)


def restore_scheduled_automations() -> None:
    if not JOB_SCHEDULER.running:
        return

    now = datetime.now(timezone.utc)

    with AUTOMATIONS_LOCK:
        automations_snapshot = deepcopy(AUTOMATIONS)

    for automation_id, automation in automations_snapshot.items():
        status = automation.get("status", "active")
        schedule_type = automation.get("schedule_type", "once")
        interval_minutes = int(automation.get("interval_minutes") or 0)
        last_job_id = automation.get("last_job_id")

        if schedule_type == "once":
            if status == "completed" or last_job_id:
                continue
            run_at_text = automation.get("run_at")
            try:
                run_at = parse_run_at(run_at_text)
            except HTTPException:
                run_at = now
            if run_at < now:
                run_at = now
            schedule_automation_execution(automation_id, run_at, None)
        elif schedule_type == "interval":
            if interval_minutes < 1:
                continue
            run_at_text = automation.get("next_run_at") or automation.get("run_at")
            try:
                run_at = parse_run_at(run_at_text)
            except HTTPException:
                run_at = now
            if run_at < now:
                run_at = now
            schedule_automation_execution(automation_id, run_at, interval_minutes)
        else:
            continue

        if status == "paused":
            try:
                JOB_SCHEDULER.pause_job(automation_scheduler_job_id(automation_id))
            except Exception:
                logger.debug("Automation %s was not pausable during restore.", automation_id)


def sync_state_and_restore() -> None:
    if not SCHEDULER_IS_LEADER:
        return

    try:
        load_state_from_db()
        restore_scheduled_jobs()
        restore_scheduled_automations()
    except Exception:
        logger.exception("State sync failed.")


def refresh_state_cache() -> None:
    try:
        load_state_from_db()
    except Exception:
        logger.exception("Could not refresh state cache from database.")


def sanitize_connector_config(config: dict[str, Any] | None) -> dict[str, Any]:
    config_data = config or {}
    sensitive_tokens = ("password", "secret", "token", "key")
    sanitized: dict[str, Any] = {}

    for key, value in config_data.items():
        key_text = str(key)
        if any(token in key_text.lower() for token in sensitive_tokens):
            sanitized[key_text] = "***"
        else:
            sanitized[key_text] = value

    return sanitized


def public_connector_record(connector: dict) -> dict:
    public = deepcopy(connector)
    public.pop("_config", None)
    public["config"] = sanitize_connector_config(connector.get("_config", {}))
    return public


def get_connector_record(connector_id: str, include_private: bool = False) -> dict | None:
    with CONNECTORS_LOCK:
        connector = CONNECTORS.get(connector_id)

    if not connector:
        return None

    return deepcopy(connector) if include_private else public_connector_record(connector)


def list_connector_records() -> list[dict]:
    with CONNECTORS_LOCK:
        connectors = [public_connector_record(connector) for connector in CONNECTORS.values()]

    return sorted(connectors, key=lambda connector: connector.get("created_at", ""), reverse=True)


def ensure_default_connector() -> None:
    created = False
    with CONNECTORS_LOCK:
        if DEFAULT_CONNECTOR_ID in CONNECTORS:
            return

        CONNECTORS[DEFAULT_CONNECTOR_ID] = {
            "connector_id": DEFAULT_CONNECTOR_ID,
            "name": "Built-in auto_resumes",
            "connector_type": "auto_resumes",
            "_config": {"folder": str(AUTO_RESUME_DIR)},
            "created_at": now_utc_iso(),
            "last_used_at": None,
            "status": "active",
        }
        created = True

    if created:
        save_connector_state(DEFAULT_CONNECTOR_ID)


def normalize_connector_type(value: str) -> str:
    connector_type = (value or "").strip().lower()
    if connector_type not in SUPPORTED_CONNECTOR_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"connector_type must be one of: {', '.join(sorted(SUPPORTED_CONNECTOR_TYPES))}.",
        )
    return connector_type


def validate_connector_config(connector_type: str, config: dict[str, Any] | None) -> dict[str, Any]:
    config_data = config or {}

    if connector_type == "auto_resumes":
        folder_value = str(config_data.get("folder", "")).strip()
        folder = Path(folder_value).expanduser() if folder_value else AUTO_RESUME_DIR
        return {"folder": str(folder)}

    if connector_type == "local_folder":
        path_value = str(config_data.get("path", "")).strip()
        if not path_value:
            raise HTTPException(status_code=400, detail="local_folder connector requires config.path.")
        return {"path": str(Path(path_value).expanduser())}

    if connector_type == "url_list":
        urls = config_data.get("urls")
        if not isinstance(urls, list):
            raise HTTPException(status_code=400, detail="url_list connector requires config.urls as a list.")

        normalized_urls = [str(item).strip() for item in urls if str(item).strip()]
        if not normalized_urls:
            raise HTTPException(status_code=400, detail="config.urls must include at least one PDF URL.")
        if len(normalized_urls) > MAX_UPLOAD_FILES:
            raise HTTPException(
                status_code=400,
                detail=f"config.urls supports at most {MAX_UPLOAD_FILES} files per run.",
            )

        return {"urls": normalized_urls}

    raise HTTPException(status_code=400, detail="Unsupported connector_type.")


def create_connector_record(request: ConnectorRequest) -> dict:
    connector_name = request.name.strip()
    if not connector_name:
        raise HTTPException(status_code=400, detail="Connector name is required.")

    connector_type = normalize_connector_type(request.connector_type)
    normalized_config = validate_connector_config(connector_type, request.config)
    connector_id = uuid4().hex[:16]

    connector = {
        "connector_id": connector_id,
        "name": connector_name,
        "connector_type": connector_type,
        "_config": normalized_config,
        "created_at": now_utc_iso(),
        "last_used_at": None,
        "status": "active",
    }

    with CONNECTORS_LOCK:
        CONNECTORS[connector_id] = connector

    save_connector_state(connector_id)
    logger.info("Connector %s (%s) registered.", connector_id, connector_type)
    return public_connector_record(connector)


def touch_connector(connector_id: str) -> None:
    touched = False
    with CONNECTORS_LOCK:
        if connector_id in CONNECTORS:
            CONNECTORS[connector_id]["last_used_at"] = now_utc_iso()
            touched = True

    if touched:
        save_connector_state(connector_id)


def remove_connector(connector_id: str) -> dict | None:
    if connector_id == DEFAULT_CONNECTOR_ID:
        raise HTTPException(status_code=400, detail="The default auto connector cannot be removed.")

    with CONNECTORS_LOCK:
        connector = CONNECTORS.pop(connector_id, None)

    if connector:
        delete_state_record("connectors", "connector_id", connector_id)

    return public_connector_record(connector) if connector else None


def compose_shortlist_email(
    job_id: str,
    job_description: str,
    shortlist: list[dict],
    email_note: str | None = None,
) -> str:
    lines = []
    lines.append("Your AI resume ranking job has completed.")
    lines.append(f"Job ID: {job_id}")
    lines.append("")

    if email_note:
        lines.append(f"Message: {email_note.strip()}")
        lines.append("")

    lines.append("Job description (trimmed):")
    lines.append(job_description[:500])
    lines.append("")
    lines.append(f"Shortlisted candidates: {len(shortlist)}")
    lines.append("")

    if not shortlist:
        lines.append("No candidates met the shortlist threshold for this run.")
        return "\n".join(lines)

    lines.append("Top shortlisted candidates:")
    for index, candidate in enumerate(shortlist, start=1):
        name = candidate.get("file", "Unnamed resume")
        combined = float(candidate.get("combined_score", candidate.get("final_score", 0.0)))
        match_score = float(candidate.get("match_score", 0.0))
        interest_score = float(candidate.get("interest_score", 0.0))
        lines.append(
            f"{index}. {name} | combined={combined:.4f} | match={match_score:.4f} | interest={interest_score:.4f}"
        )

    lines.append("")
    lines.append("Generated by AI Resume Ranker.")
    return "\n".join(lines)


def send_shortlist_email(
    recipient: str,
    job_id: str,
    job_description: str,
    shortlist: list[dict],
    email_note: str | None = None,
) -> str:
    if not SMTP_HOST or not SMTP_FROM_EMAIL:
        raise RuntimeError("SMTP is not configured. Set SMTP_HOST and SMTP_FROM_EMAIL.")

    message = EmailMessage()
    message["From"] = SMTP_FROM_EMAIL
    message["To"] = recipient
    message["Subject"] = f"Resume Ranking Completed - Job {job_id[:8]}"
    message.set_content(compose_shortlist_email(job_id, job_description, shortlist, email_note))

    with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=30) as smtp:
        if SMTP_USE_TLS:
            smtp.starttls(context=ssl.create_default_context())

        if SMTP_USERNAME:
            smtp.login(SMTP_USERNAME, SMTP_PASSWORD)

        smtp.send_message(message)

    return f"Shortlist email sent to {recipient}."


def create_job_record(
    job_description: str,
    run_at: datetime,
    resume_folder: Path | None = None,
    uploaded_files: list[str] | None = None,
    connector_id: str | None = None,
    automation_id: str | None = None,
    notify_email: str | None = None,
    email_note: str | None = None,
) -> dict:
    job_id = uuid4().hex
    selected_connector_id = connector_id or None
    if selected_connector_id:
        selected_connector_id = normalize_connector_id(selected_connector_id)
        if not get_connector_record(selected_connector_id):
            raise HTTPException(status_code=404, detail=f"Connector '{selected_connector_id}' not found.")

    resume_source = "manual_upload"
    agent_type = "manual_upload_agent"

    if not resume_folder:
        if selected_connector_id:
            resume_source = f"connector:{selected_connector_id}"
            agent_type = "connector_agent"
        else:
            resume_source = "auto_resumes"
            agent_type = "auto_fetch_agent"

    job = {
        "job_id": job_id,
        "job_description": job_description,
        "status": "scheduled",
        "created_at": now_utc_iso(),
        "started_at": None,
        "completed_at": None,
        "results": [],
        "shortlist": [],
        "metrics": {},
        "agent_summary": {},
        "run_at": run_at.isoformat(),
        "uploaded_files": uploaded_files or [],
        "resume_source": resume_source,
        "agent_type": agent_type,
        "connector_id": selected_connector_id,
        "automation_id": automation_id,
        "agent_trace": [],
        "agent_decisions": [],
        "notify_email": notify_email,
        "email_note": email_note or "",
        "email_status": "not_requested" if not notify_email else "pending",
        "email_detail": "No email requested." if not notify_email else "Will send when ranking completes.",
    }

    if resume_folder:
        job["_resume_folder"] = str(resume_folder)

    with JOBS_LOCK:
        JOBS[job_id] = job

    save_job_state(job_id)
    logger.info("Job %s scheduled for %s", job_id, job["run_at"])
    return public_job_record(job)


def get_job_record(job_id: str, include_private: bool = False) -> dict | None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)

        if not job:
            return None

        return deepcopy(job) if include_private else public_job_record(job)


def update_job_record(job_id: str, **updates) -> None:
    with JOBS_LOCK:
        if job_id not in JOBS:
            raise KeyError(job_id)

        JOBS[job_id].update(updates)

    save_job_state(job_id)


def add_job_event(job_id: str, step: str, status: str, detail: str) -> None:
    event = {
        "time": datetime.now(timezone.utc).isoformat(),
        "step": step,
        "status": status,
        "detail": detail,
    }

    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].setdefault("agent_trace", []).append(event)

    save_job_state(job_id)


def add_job_decision(
    job_id: str,
    stage: str,
    observation: str,
    decision: str,
    action: str,
    outcome: str,
    metadata: dict[str, Any] | None = None,
) -> None:
    event: dict[str, Any] = {
        "time": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "observation": observation,
        "decision": decision,
        "action": action,
        "outcome": outcome,
    }

    if metadata:
        event["metadata"] = deepcopy(metadata)

    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].setdefault("agent_decisions", []).append(event)

    save_job_state(job_id)


def summarize_run_quality(results: list[dict], shortlist: list[dict]) -> dict[str, Any]:
    candidate_count = len(results)
    shortlisted_count = len(shortlist)
    target_shortlist = min(max(1, AGENT_MIN_SHORTLIST_TARGET), SHORTLIST_LIMIT)
    top_combined = max(
        (float(item.get("combined_score", item.get("final_score", 0.0))) for item in results),
        default=0.0,
    )
    avg_combined = (
        sum(float(item.get("combined_score", item.get("final_score", 0.0))) for item in results) / candidate_count
        if candidate_count
        else 0.0
    )
    avg_match = (
        sum(float(item.get("match_score", 0.0)) for item in results) / candidate_count if candidate_count else 0.0
    )
    qualified_count = sum(
        1 for item in results if float(item.get("combined_score", item.get("final_score", 0.0))) > SHORTLIST_MIN_SCORE
    )

    goal_met = (shortlisted_count >= target_shortlist) or (top_combined >= AGENT_MIN_ACCEPTABLE_TOP_SCORE)

    if shortlisted_count >= target_shortlist and top_combined >= AGENT_MIN_ACCEPTABLE_TOP_SCORE:
        quality_label = "strong"
    elif shortlisted_count > 0 or top_combined >= max(0.5, AGENT_MIN_ACCEPTABLE_TOP_SCORE - 0.1):
        quality_label = "moderate"
    else:
        quality_label = "weak"

    return {
        "candidate_count": candidate_count,
        "shortlisted_count": shortlisted_count,
        "target_shortlist": target_shortlist,
        "qualified_count": qualified_count,
        "top_combined_score": round(float(top_combined), 4),
        "avg_combined_score": round(float(avg_combined), 4),
        "avg_match_score": round(float(avg_match), 4),
        "goal_met": goal_met,
        "quality_label": quality_label,
    }


def is_better_candidate_pool(first: dict[str, Any], second: dict[str, Any]) -> bool:
    if first.get("shortlisted_count", 0) != second.get("shortlisted_count", 0):
        return int(first.get("shortlisted_count", 0)) > int(second.get("shortlisted_count", 0))

    if first.get("top_combined_score", 0.0) != second.get("top_combined_score", 0.0):
        return float(first.get("top_combined_score", 0.0)) > float(second.get("top_combined_score", 0.0))

    return float(first.get("avg_combined_score", 0.0)) >= float(second.get("avg_combined_score", 0.0))


def estimate_business_impact(candidate_count: int, runtime_seconds: float, shortlisted_count: int) -> dict[str, float]:
    candidate_total = max(0, int(candidate_count))
    runtime = max(0.0, float(runtime_seconds))
    manual_minutes_per_resume = max(0.1, MANUAL_REVIEW_MINUTES_PER_RESUME)
    automated_minutes_per_resume = max(0.05, AUTOMATED_REVIEW_MINUTES_PER_RESUME)
    manual_cost_per_resume = max(0.0, MANUAL_COST_PER_RESUME_USD)
    automated_cost_per_run = max(0.0, AUTOMATED_COST_PER_RUN_USD)

    estimated_manual_minutes = candidate_total * manual_minutes_per_resume
    estimated_automated_minutes = max(runtime / 60.0, candidate_total * automated_minutes_per_resume)
    time_saved_minutes = max(0.0, estimated_manual_minutes - estimated_automated_minutes)
    time_saved_percent = (time_saved_minutes / estimated_manual_minutes * 100.0) if estimated_manual_minutes else 0.0

    manual_cost = candidate_total * manual_cost_per_resume
    automated_cost = automated_cost_per_run if candidate_total else 0.0
    cost_saved = max(0.0, manual_cost - automated_cost)

    runtime_hours = max(runtime / 3600.0, 1e-6)
    ai_throughput = candidate_total / runtime_hours if candidate_total else 0.0
    manual_throughput = 60.0 / manual_minutes_per_resume
    throughput_gain = (ai_throughput / manual_throughput) if manual_throughput else 0.0
    shortlist_rate = (shortlisted_count / candidate_total) if candidate_total else 0.0

    return {
        "estimated_manual_review_minutes": round(float(estimated_manual_minutes), 2),
        "estimated_automated_review_minutes": round(float(estimated_automated_minutes), 2),
        "estimated_time_saved_minutes": round(float(time_saved_minutes), 2),
        "estimated_time_saved_percent": round(float(time_saved_percent), 2),
        "estimated_manual_cost_usd": round(float(manual_cost), 2),
        "estimated_automated_cost_usd": round(float(automated_cost), 2),
        "estimated_cost_saved_usd": round(float(cost_saved), 2),
        "manual_throughput_resumes_per_hour": round(float(manual_throughput), 2),
        "ai_throughput_resumes_per_hour": round(float(ai_throughput), 2),
        "throughput_gain_x": round(float(throughput_gain), 2),
        "shortlist_rate": round(float(shortlist_rate), 4),
    }


def build_job_metrics(
    results: list[dict],
    shortlist: list[dict],
    started_at: datetime,
    finished_at: datetime,
    source_candidate_count: int | None = None,
) -> dict[str, Any]:
    runtime_seconds = max(0.0, (finished_at - started_at).total_seconds())
    quality = summarize_run_quality(results, shortlist)
    impact = estimate_business_impact(quality["candidate_count"], runtime_seconds, quality["shortlisted_count"])
    source_count = source_candidate_count if source_candidate_count is not None else quality["candidate_count"]

    return {
        "started_at": started_at.isoformat(),
        "completed_at": finished_at.isoformat(),
        "runtime_seconds": round(float(runtime_seconds), 3),
        "source_candidate_count": int(max(0, source_count)),
        "candidate_count": int(quality["candidate_count"]),
        "shortlist_count": int(quality["shortlisted_count"]),
        "qualified_count": int(quality["qualified_count"]),
        "target_shortlist": int(quality["target_shortlist"]),
        "avg_match_score": round(float(quality["avg_match_score"]), 4),
        "avg_combined_score": round(float(quality["avg_combined_score"]), 4),
        "top_combined_score": round(float(quality["top_combined_score"]), 4),
        "quality_label": str(quality["quality_label"]),
        "goal_met": bool(quality["goal_met"]),
        **impact,
    }


def build_system_impact(jobs: list[dict]) -> dict[str, Any]:
    total_jobs = len(jobs)
    completed_jobs = [job for job in jobs if job.get("status") == "completed"]
    running_jobs = [job for job in jobs if job.get("status") in {"scheduled", "running"}]
    failed_jobs = [job for job in jobs if job.get("status") == "failed"]

    completed_count = len(completed_jobs)
    candidate_total = 0
    shortlist_total = 0
    total_runtime_seconds = 0.0
    total_effective_automated_minutes = 0.0
    total_time_saved_minutes = 0.0
    total_cost_saved_usd = 0.0
    avg_match_components: list[float] = []
    avg_shortlist_rate_components: list[float] = []
    autonomous_actions = 0
    decision_events = 0

    for job in completed_jobs:
        metrics = job.get("metrics") or {}
        candidate_count = int(metrics.get("candidate_count") or len(job.get("results") or []))
        shortlist_count = int(metrics.get("shortlist_count") or len(job.get("shortlist") or []))
        candidate_total += candidate_count
        shortlist_total += shortlist_count
        runtime_seconds = float(metrics.get("runtime_seconds") or 0.0)
        total_runtime_seconds += runtime_seconds

        if runtime_seconds > 0:
            automated_minutes = runtime_seconds / 60.0
        else:
            automated_minutes = max(0.05, AUTOMATED_REVIEW_MINUTES_PER_RESUME) * candidate_count
        total_effective_automated_minutes += automated_minutes

        if metrics.get("estimated_time_saved_minutes") is not None:
            total_time_saved_minutes += float(metrics.get("estimated_time_saved_minutes") or 0.0)
        else:
            fallback_impact = estimate_business_impact(candidate_count, automated_minutes * 60.0, shortlist_count)
            total_time_saved_minutes += float(fallback_impact.get("estimated_time_saved_minutes", 0.0))
            total_cost_saved_usd += float(fallback_impact.get("estimated_cost_saved_usd", 0.0))

        if metrics.get("estimated_cost_saved_usd") is not None:
            total_cost_saved_usd += float(metrics.get("estimated_cost_saved_usd") or 0.0)

        if metrics.get("avg_match_score") is not None:
            avg_match_components.append(float(metrics.get("avg_match_score") or 0.0))
        elif candidate_count:
            match_values = [float(item.get("match_score", 0.0)) for item in (job.get("results") or [])]
            if match_values:
                avg_match_components.append(sum(match_values) / len(match_values))

        if metrics.get("shortlist_rate") is not None:
            avg_shortlist_rate_components.append(float(metrics.get("shortlist_rate") or 0.0))
        elif candidate_count:
            avg_shortlist_rate_components.append(shortlist_count / candidate_count)

        for decision in job.get("agent_decisions") or []:
            decision_events += 1
            action = str(decision.get("action", "")).strip().lower()
            if action and action not in {"none", "finalize"}:
                autonomous_actions += 1

    avg_runtime_seconds = (total_runtime_seconds / completed_count) if completed_count else 0.0
    avg_match_score = (sum(avg_match_components) / len(avg_match_components)) if avg_match_components else 0.0
    avg_shortlist_rate = (
        sum(avg_shortlist_rate_components) / len(avg_shortlist_rate_components) if avg_shortlist_rate_components else 0.0
    )

    effective_runtime_hours = max(total_effective_automated_minutes / 60.0, 1e-6)
    throughput_per_hour = (candidate_total / effective_runtime_hours) if candidate_total else 0.0

    return {
        "generated_at": now_utc_iso(),
        "job_counts": {
            "total": total_jobs,
            "running": len(running_jobs),
            "completed": completed_count,
            "failed": len(failed_jobs),
        },
        "candidate_totals": {
            "processed": candidate_total,
            "shortlisted": shortlist_total,
        },
        "outcomes": {
            "estimated_time_saved_minutes": round(float(total_time_saved_minutes), 2),
            "estimated_cost_saved_usd": round(float(total_cost_saved_usd), 2),
            "throughput_resumes_per_hour": round(float(throughput_per_hour), 2),
            "avg_runtime_seconds": round(float(avg_runtime_seconds), 3),
            "avg_match_score": round(float(avg_match_score), 4),
            "avg_shortlist_rate": round(float(avg_shortlist_rate), 4),
        },
        "agent_activity": {
            "decision_events": decision_events,
            "autonomous_actions": autonomous_actions,
        },
    }


def list_job_records() -> list[dict]:
    with JOBS_LOCK:
        jobs = [public_job_record(job) for job in JOBS.values()]

    return sorted(jobs, key=lambda job: job.get("run_at", ""), reverse=True)


def automation_scheduler_job_id(automation_id: str) -> str:
    return f"resume_ranker_automation_{automation_id}"


def public_automation_record(automation: dict) -> dict:
    return {key: deepcopy(value) for key, value in automation.items() if not key.startswith("_")}


def get_automation_record(automation_id: str, include_private: bool = False) -> dict | None:
    with AUTOMATIONS_LOCK:
        automation = AUTOMATIONS.get(automation_id)

    if not automation:
        return None

    return deepcopy(automation) if include_private else public_automation_record(automation)


def list_automation_records() -> list[dict]:
    with AUTOMATIONS_LOCK:
        rules = [public_automation_record(rule) for rule in AUTOMATIONS.values()]

    return sorted(rules, key=lambda rule: rule.get("created_at", ""), reverse=True)


def update_automation_next_run(automation_id: str) -> None:
    with AUTOMATIONS_LOCK:
        automation = AUTOMATIONS.get(automation_id)
        scheduler_id = automation.get("_scheduler_job_id") if automation else None

    if not scheduler_id:
        return

    scheduler_job = JOB_SCHEDULER.get_job(scheduler_id)
    next_run_time = getattr(scheduler_job, "next_run_time", None) if scheduler_job else None
    next_run_at = next_run_time.isoformat() if next_run_time else None

    with AUTOMATIONS_LOCK:
        if automation_id in AUTOMATIONS:
            AUTOMATIONS[automation_id]["next_run_at"] = next_run_at
            AUTOMATIONS[automation_id]["updated_at"] = now_utc_iso()

    save_automation_state(automation_id)


def schedule_automation_execution(
    automation_id: str,
    run_at: datetime,
    interval_minutes: int | None = None,
) -> None:
    if not SCHEDULER_IS_LEADER:
        logger.info("Automation %s persisted; waiting for scheduler leader.", automation_id)
        return

    scheduler_id = automation_scheduler_job_id(automation_id)

    if interval_minutes is None:
        JOB_SCHEDULER.add_job(
            trigger_automation_job,
            trigger="date",
            run_date=run_at,
            args=[automation_id],
            id=scheduler_id,
            replace_existing=True,
            misfire_grace_time=3600,
            max_instances=1,
        )
    else:
        JOB_SCHEDULER.add_job(
            trigger_automation_job,
            trigger="interval",
            minutes=interval_minutes,
            next_run_time=run_at,
            args=[automation_id],
            id=scheduler_id,
            replace_existing=True,
            misfire_grace_time=3600,
            max_instances=1,
            coalesce=True,
        )

    with AUTOMATIONS_LOCK:
        if automation_id in AUTOMATIONS:
            AUTOMATIONS[automation_id]["_scheduler_job_id"] = scheduler_id

    save_automation_state(automation_id)

    update_automation_next_run(automation_id)


def create_automation_record(request: AutomationRequest) -> dict:
    clean_job_description = request.job_description.strip()
    if not clean_job_description:
        raise HTTPException(status_code=400, detail="Job description is required.")

    if request.interval_minutes is not None and request.interval_minutes < 1:
        raise HTTPException(status_code=400, detail="interval_minutes must be greater than 0.")

    connector_id = normalize_connector_id(request.connector_id)
    if connector_id and not get_connector_record(connector_id):
        raise HTTPException(status_code=404, detail=f"Connector '{connector_id}' not found.")

    notify_email = normalize_notify_email(request.notify_email)
    run_at = normalize_run_at(request.run_at) if request.run_at else datetime.now(timezone.utc)
    schedule_type = "interval" if request.interval_minutes else "once"
    automation_id = uuid4().hex
    automation_name = request.name.strip() if request.name else ""
    created_time = now_utc_iso()

    automation = {
        "automation_id": automation_id,
        "name": automation_name or f"Automation {automation_id[:8]}",
        "job_description": clean_job_description,
        "connector_id": connector_id,
        "schedule_type": schedule_type,
        "run_at": run_at.isoformat(),
        "interval_minutes": request.interval_minutes,
        "status": "active",
        "created_at": created_time,
        "updated_at": created_time,
        "last_job_id": None,
        "last_run_at": None,
        "next_run_at": None,
        "last_error": None,
        "notify_email": notify_email,
        "email_note": request.email_note or "",
    }

    with AUTOMATIONS_LOCK:
        AUTOMATIONS[automation_id] = automation

    save_automation_state(automation_id)
    schedule_automation_execution(automation_id, run_at, request.interval_minutes)
    logger.info("Automation %s scheduled (%s).", automation_id, schedule_type)
    return public_automation_record(automation)


def trigger_automation_job(automation_id: str) -> None:
    with AUTOMATIONS_LOCK:
        automation = AUTOMATIONS.get(automation_id)
        if not automation or automation.get("status") != "active":
            return
        snapshot = deepcopy(automation)

    run_time = datetime.now(timezone.utc)
    try:
        job = schedule_job_record(
            snapshot["job_description"],
            run_time,
            connector_id=snapshot.get("connector_id"),
            automation_id=automation_id,
            notify_email=snapshot.get("notify_email"),
            email_note=snapshot.get("email_note"),
        )
    except Exception as exc:
        logger.exception("Automation %s could not schedule a job.", automation_id)
        with AUTOMATIONS_LOCK:
            if automation_id in AUTOMATIONS:
                AUTOMATIONS[automation_id]["updated_at"] = now_utc_iso()
                AUTOMATIONS[automation_id]["last_error"] = str(exc)
        save_automation_state(automation_id)
        return

    with AUTOMATIONS_LOCK:
        if automation_id not in AUTOMATIONS:
            return
        AUTOMATIONS[automation_id]["last_job_id"] = job["job_id"]
        AUTOMATIONS[automation_id]["last_run_at"] = run_time.isoformat()
        AUTOMATIONS[automation_id]["updated_at"] = now_utc_iso()
        AUTOMATIONS[automation_id]["last_error"] = None
        if snapshot.get("schedule_type") == "once":
            AUTOMATIONS[automation_id]["status"] = "completed"
            AUTOMATIONS[automation_id]["next_run_at"] = None

    save_automation_state(automation_id)

    if snapshot.get("schedule_type") == "interval":
        update_automation_next_run(automation_id)

    logger.info("Automation %s triggered job %s.", automation_id, job["job_id"])


def pause_automation_record(automation_id: str) -> dict:
    with AUTOMATIONS_LOCK:
        automation = AUTOMATIONS.get(automation_id)
        if not automation:
            raise HTTPException(status_code=404, detail="Automation not found.")
        scheduler_id = automation.get("_scheduler_job_id")
        if automation.get("status") == "completed":
            raise HTTPException(status_code=400, detail="Completed one-time automation cannot be paused.")
        if automation.get("status") == "paused":
            return public_automation_record(automation)

    if scheduler_id and SCHEDULER_IS_LEADER:
        try:
            JOB_SCHEDULER.pause_job(scheduler_id)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not pause automation: {exc}")

    with AUTOMATIONS_LOCK:
        automation = AUTOMATIONS.get(automation_id)
        if not automation:
            raise HTTPException(status_code=404, detail="Automation not found.")
        automation["status"] = "paused"
        automation["next_run_at"] = None
        automation["updated_at"] = now_utc_iso()
        public = public_automation_record(automation)

    save_automation_state(automation_id)
    return public


def resume_automation_record(automation_id: str) -> dict:
    with AUTOMATIONS_LOCK:
        automation = AUTOMATIONS.get(automation_id)
        if not automation:
            raise HTTPException(status_code=404, detail="Automation not found.")
        scheduler_id = automation.get("_scheduler_job_id")
        if automation.get("status") == "completed":
            raise HTTPException(status_code=400, detail="Completed one-time automation cannot be resumed.")
        if automation.get("status") != "paused":
            return public_automation_record(automation)

    if scheduler_id and SCHEDULER_IS_LEADER:
        try:
            JOB_SCHEDULER.resume_job(scheduler_id)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not resume automation: {exc}")

    with AUTOMATIONS_LOCK:
        automation = AUTOMATIONS.get(automation_id)
        if not automation:
            raise HTTPException(status_code=404, detail="Automation not found.")
        automation["status"] = "active"
        automation["updated_at"] = now_utc_iso()

    save_automation_state(automation_id)

    update_automation_next_run(automation_id)
    return get_automation_record(automation_id) or {}


def remove_automation_record(automation_id: str) -> dict | None:
    with AUTOMATIONS_LOCK:
        automation = AUTOMATIONS.pop(automation_id, None)

    if not automation:
        return None

    scheduler_id = automation.get("_scheduler_job_id")
    if scheduler_id:
        try:
            JOB_SCHEDULER.remove_job(scheduler_id)
        except Exception:
            logger.debug("Scheduler job %s was already removed.", scheduler_id)

    delete_state_record("automations", "automation_id", automation_id)
    return public_automation_record(automation)


def build_shortlist(results: list[dict]) -> list[dict]:
    return [result for result in results if result.get("shortlisted")][:SHORTLIST_LIMIT]


def schedule_job_execution(job_id: str, run_at: datetime) -> None:
    if not SCHEDULER_IS_LEADER:
        logger.info("Job %s persisted; waiting for scheduler leader.", job_id)
        return

    JOB_SCHEDULER.add_job(
        process_job,
        trigger="date",
        run_date=run_at,
        args=[job_id],
        id=f"resume_ranker_job_{job_id}",
        replace_existing=True,
        misfire_grace_time=3600,
    )


def schedule_job_record(
    job_description: str,
    run_at: datetime,
    resume_folder: Path | None = None,
    uploaded_files: list[str] | None = None,
    connector_id: str | None = None,
    automation_id: str | None = None,
    notify_email: str | None = None,
    email_note: str | None = None,
) -> dict:
    job = create_job_record(
        job_description,
        run_at,
        resume_folder=resume_folder,
        uploaded_files=uploaded_files,
        connector_id=connector_id,
        automation_id=automation_id,
        notify_email=notify_email,
        email_note=email_note,
    )
    schedule_job_execution(job["job_id"], run_at)
    return job


def list_pdf_files(folder: Path) -> list[Path]:
    return sorted(
        [file_path for file_path in folder.iterdir() if file_path.is_file() and file_path.suffix.lower() == ".pdf"],
        key=lambda file_path: file_path.name.lower(),
    )


def ensure_pdf_files(folder: Path, source_name: str) -> list[Path]:
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"{source_name} folder does not exist: {folder}")

    pdf_files = list_pdf_files(folder)
    if not pdf_files:
        raise FileNotFoundError(f"No PDF resumes found in {folder}.")

    return pdf_files


def fetch_resumes() -> Path:
    AUTO_RESUME_DIR.mkdir(exist_ok=True)
    pdf_files = ensure_pdf_files(AUTO_RESUME_DIR, "auto_resumes")

    logger.info("Fetched %s resume(s) from %s.", len(pdf_files), AUTO_RESUME_DIR)
    return AUTO_RESUME_DIR


def get_auto_resume_inventory() -> dict:
    AUTO_RESUME_DIR.mkdir(exist_ok=True)
    pdf_files = [file_path.name for file_path in list_pdf_files(AUTO_RESUME_DIR)]
    return {
        "source": "auto_resumes",
        "folder": str(AUTO_RESUME_DIR),
        "count": len(pdf_files),
        "files": pdf_files,
    }


def guess_filename_from_url(url: str, index: int) -> str:
    parsed = urlparse(url)
    candidate = Path(parsed.path).name or f"resume_{index}.pdf"
    if not candidate.lower().endswith(".pdf"):
        candidate = f"{candidate}.pdf"
    return candidate


def download_pdf_from_url(url: str, folder: Path, index: int) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Only http/https URLs are supported: {url}")

    file_name = sanitize_filename(guess_filename_from_url(url, index))
    destination = unique_path(folder, file_name)
    request = UrlRequest(url, headers={"User-Agent": "AI-Resume-Ranker/1.0"})
    total_bytes = 0
    first_chunk = b""

    with urlopen(request, timeout=30) as response:  # noqa: S310
        with destination.open("wb") as output_file:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                if not first_chunk:
                    first_chunk = chunk[:5]
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise ValueError(f"{file_name} exceeds the {MAX_UPLOAD_MB} MB limit.")
                output_file.write(chunk)

    if not first_chunk.startswith(b"%PDF"):
        destination.unlink(missing_ok=True)
        raise ValueError(f"{url} did not return a valid PDF document.")

    return destination.name


def fetch_resumes_from_connector(connector_id: str | None) -> tuple[Path, bool, dict]:
    resolved_connector_id = normalize_connector_id(connector_id) if connector_id else None
    if not resolved_connector_id:
        resume_folder = fetch_resumes()
        inventory = get_auto_resume_inventory()
        return resume_folder, False, inventory

    connector = get_connector_record(resolved_connector_id, include_private=True)
    if not connector:
        raise FileNotFoundError(f"Connector '{resolved_connector_id}' not found.")

    connector_type = connector.get("connector_type")
    config = connector.get("_config", {})
    touch_connector(resolved_connector_id)

    if connector_type == "auto_resumes":
        folder = Path(str(config.get("folder", AUTO_RESUME_DIR))).expanduser()
        folder.mkdir(parents=True, exist_ok=True)
        pdf_files = ensure_pdf_files(folder, f"connector {resolved_connector_id}")
        return folder, False, {
            "source": f"connector:{resolved_connector_id}",
            "connector_id": resolved_connector_id,
            "connector_type": connector_type,
            "folder": str(folder),
            "count": len(pdf_files),
            "files": [file_path.name for file_path in pdf_files],
        }

    if connector_type == "local_folder":
        folder = Path(str(config.get("path", ""))).expanduser()
        pdf_files = ensure_pdf_files(folder, f"connector {resolved_connector_id}")
        return folder, False, {
            "source": f"connector:{resolved_connector_id}",
            "connector_id": resolved_connector_id,
            "connector_type": connector_type,
            "folder": str(folder),
            "count": len(pdf_files),
            "files": [file_path.name for file_path in pdf_files],
        }

    if connector_type == "url_list":
        urls = config.get("urls") or []
        if not isinstance(urls, list) or not urls:
            raise FileNotFoundError(f"Connector '{resolved_connector_id}' has no URLs configured.")

        UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
        download_folder = Path(tempfile.mkdtemp(prefix="connector_", dir=UPLOAD_ROOT))
        downloaded_files: list[str] = []

        try:
            for index, url in enumerate(urls, start=1):
                downloaded_files.append(download_pdf_from_url(str(url).strip(), download_folder, index))
        except Exception:
            shutil.rmtree(download_folder, ignore_errors=True)
            raise

        return download_folder, True, {
            "source": f"connector:{resolved_connector_id}",
            "connector_id": resolved_connector_id,
            "connector_type": connector_type,
            "folder": str(download_folder),
            "count": len(downloaded_files),
            "files": downloaded_files,
        }

    raise FileNotFoundError(f"Connector type '{connector_type}' is not supported.")


def get_connector_inventory(connector_id: str | None = None) -> dict:
    resolved_connector_id = normalize_connector_id(connector_id) if connector_id else None

    if not resolved_connector_id:
        return get_auto_resume_inventory()

    connector = get_connector_record(resolved_connector_id, include_private=True)
    if not connector:
        raise HTTPException(status_code=404, detail=f"Connector '{resolved_connector_id}' not found.")

    connector_type = connector.get("connector_type")
    config = connector.get("_config", {})

    if connector_type == "auto_resumes":
        folder = Path(str(config.get("folder", AUTO_RESUME_DIR))).expanduser()
        folder.mkdir(parents=True, exist_ok=True)
        files = [file_path.name for file_path in list_pdf_files(folder)]
        return {
            "source": f"connector:{resolved_connector_id}",
            "connector_id": resolved_connector_id,
            "connector_type": connector_type,
            "folder": str(folder),
            "count": len(files),
            "files": files,
        }

    if connector_type == "local_folder":
        folder = Path(str(config.get("path", ""))).expanduser()
        if not folder.exists() or not folder.is_dir():
            return {
                "source": f"connector:{resolved_connector_id}",
                "connector_id": resolved_connector_id,
                "connector_type": connector_type,
                "folder": str(folder),
                "count": 0,
                "files": [],
            }

        files = [file_path.name for file_path in list_pdf_files(folder)]
        return {
            "source": f"connector:{resolved_connector_id}",
            "connector_id": resolved_connector_id,
            "connector_type": connector_type,
            "folder": str(folder),
            "count": len(files),
            "files": files,
        }

    if connector_type == "url_list":
        urls = [str(item).strip() for item in (config.get("urls") or []) if str(item).strip()]
        file_names = [guess_filename_from_url(url, index + 1) for index, url in enumerate(urls)]
        return {
            "source": f"connector:{resolved_connector_id}",
            "connector_id": resolved_connector_id,
            "connector_type": connector_type,
            "count": len(urls),
            "files": file_names,
            "urls": urls,
        }

    raise HTTPException(status_code=400, detail=f"Unsupported connector type: {connector_type}")


def claim_job_for_execution(job_id: str) -> tuple[str, Path | None, str | None] | None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)

        if not job:
            logger.warning("Scheduled job %s was not found.", job_id)
            return None

        if job.get("status") != "scheduled":
            logger.info("Job %s skipped because status is %s.", job_id, job.get("status"))
            return None

        job["status"] = "running"

        job_description = job["job_description"]
        manual_resume_folder = Path(job["_resume_folder"]) if job.get("_resume_folder") else None
        connector_id = job.get("connector_id")

    save_job_state(job_id)
    return job_description, manual_resume_folder, connector_id


def process_job(job_id: str) -> None:
    claimed_job = claim_job_for_execution(job_id)

    if not claimed_job:
        return

    job_description, manual_resume_folder, connector_id = claimed_job
    started_at = datetime.now(timezone.utc)
    logger.info("Job %s started.", job_id)
    update_job_record(
        job_id,
        started_at=started_at.isoformat(),
        completed_at=None,
        error=None,
        metrics={},
        agent_summary={},
    )
    add_job_event(job_id, "job_start", "running", "Agent execution started.")
    add_job_decision(
        job_id,
        stage="observe",
        observation="Job accepted from scheduler and moved to running state.",
        decision="Initialize recruiter agent workflow.",
        action="load_job_context",
        outcome="Context loaded successfully.",
    )
    connector_temp_folders: list[Path] = []
    selected_run: dict[str, Any] | None = None
    attempted_runs: list[dict[str, Any]] = []

    try:
        job_snapshot = get_job_record(job_id, include_private=True) or {}
        notify_email = job_snapshot.get("notify_email")
        email_note = job_snapshot.get("email_note")
        active_connector_id = connector_id
        fallback_to_default_available = bool(active_connector_id and active_connector_id != DEFAULT_CONNECTOR_ID)
        max_iterations = 1 if manual_resume_folder else max(1, min(AGENT_MAX_SOURCE_ITERATIONS, 2))

        for iteration in range(1, max_iterations + 1):
            if manual_resume_folder:
                resume_folder = manual_resume_folder
                source_count = len(list_pdf_files(resume_folder)) if resume_folder.exists() else 0
                source_inventory = {
                    "source": "manual_upload",
                    "count": source_count,
                    "connector_id": None,
                }
                add_job_event(job_id, "candidate_discovery", "completed", "Using manually uploaded resume PDFs.")
            else:
                source_label = active_connector_id or DEFAULT_CONNECTOR_ID
                add_job_event(
                    job_id,
                    "candidate_discovery",
                    "running",
                    f"Fetching candidate PDFs from {source_label}.",
                )
                resume_folder, should_cleanup_connector_folder, source_inventory = fetch_resumes_from_connector(
                    active_connector_id
                )
                if should_cleanup_connector_folder:
                    connector_temp_folders.append(resume_folder)

                update_job_record(
                    job_id,
                    resume_source=source_inventory.get("source", job_snapshot.get("resume_source", "auto_resumes")),
                    connector_id=active_connector_id,
                )
                add_job_event(
                    job_id,
                    "candidate_discovery",
                    "completed",
                    (
                        f"Fetched {source_inventory['count']} PDF resume(s) "
                        f"from {source_inventory.get('source', source_label)}."
                    ),
                )

            if not resume_folder.exists():
                raise FileNotFoundError("The resumes folder does not exist.")

            add_job_event(
                job_id,
                "resume_ranking",
                "running",
                f"Scoring candidates from source iteration {iteration}.",
            )
            results = rank_resumes(job_description, resume_folder)
            shortlist = build_shortlist(results)
            quality = summarize_run_quality(results, shortlist)
            source_name = str(source_inventory.get("source", "unknown"))
            source_count = int(source_inventory.get("count", len(results)))

            attempted_runs.append(
                {
                    "iteration": iteration,
                    "source": source_name,
                    "connector_id": active_connector_id,
                    "results": results,
                    "shortlist": shortlist,
                    "quality": quality,
                    "source_count": source_count,
                }
            )

            if selected_run is None or is_better_candidate_pool(quality, selected_run["quality"]):
                selected_run = attempted_runs[-1]

            observation = (
                f"Iteration {iteration} from {source_name}: "
                f"{quality['shortlisted_count']} shortlisted / {quality['candidate_count']} candidates, "
                f"top score {quality['top_combined_score']:.4f}."
            )

            if manual_resume_folder:
                add_job_decision(
                    job_id,
                    stage="decide",
                    observation=observation,
                    decision="Manual upload run cannot auto-expand source.",
                    action="finalize",
                    outcome="Proceeding with the manual candidate pool.",
                    metadata={"iteration": iteration, "source": source_name},
                )
                break

            if quality["goal_met"]:
                add_job_decision(
                    job_id,
                    stage="decide",
                    observation=observation,
                    decision="Candidate pool quality target met.",
                    action="finalize",
                    outcome="No further source expansion needed.",
                    metadata={"iteration": iteration, "source": source_name},
                )
                add_job_event(
                    job_id,
                    "agent_decision",
                    "completed",
                    "Quality gate passed. Finalizing the candidate set.",
                )
                break

            if iteration >= max_iterations:
                add_job_decision(
                    job_id,
                    stage="decide",
                    observation=observation,
                    decision="Max source iterations reached.",
                    action="finalize",
                    outcome="Returning the strongest available candidate pool.",
                    metadata={"iteration": iteration, "source": source_name},
                )
                add_job_event(
                    job_id,
                    "agent_decision",
                    "completed",
                    "Reached maximum source iterations. Finalizing best available candidates.",
                )
                break

            if fallback_to_default_available and active_connector_id != DEFAULT_CONNECTOR_ID:
                add_job_decision(
                    job_id,
                    stage="act",
                    observation=observation,
                    decision="Primary connector produced limited shortlist quality.",
                    action=f"switch_source:{DEFAULT_CONNECTOR_ID}",
                    outcome="Expanded discovery to default auto_resumes source.",
                    metadata={"from_connector": active_connector_id, "to_connector": DEFAULT_CONNECTOR_ID},
                )
                add_job_event(
                    job_id,
                    "agent_decision",
                    "running",
                    "Shortlist below target. Expanding search with default auto source.",
                )
                active_connector_id = DEFAULT_CONNECTOR_ID
                fallback_to_default_available = False
                continue

            add_job_decision(
                job_id,
                stage="decide",
                observation=observation,
                decision="No additional source available for expansion.",
                action="finalize",
                outcome="Proceeding with the best current results.",
                metadata={"iteration": iteration, "source": source_name},
            )
            break

        if not selected_run:
            raise RuntimeError("Agent could not evaluate candidates from the configured sources.")

        results = selected_run["results"]
        shortlist = selected_run["shortlist"]
        selected_quality = selected_run["quality"]
        finished_at = datetime.now(timezone.utc)
        metrics = build_job_metrics(
            results,
            shortlist,
            started_at,
            finished_at,
            source_candidate_count=selected_run.get("source_count"),
        )
        attempted_summary = [
            {
                "iteration": run["iteration"],
                "source": run["source"],
                "shortlist_count": run["quality"]["shortlisted_count"],
                "candidate_count": run["quality"]["candidate_count"],
                "top_combined_score": run["quality"]["top_combined_score"],
                "quality_label": run["quality"]["quality_label"],
            }
            for run in attempted_runs
        ]
        agent_summary = {
            "mode": "manual" if manual_resume_folder else "autonomous",
            "iterations": len(attempted_runs),
            "selected_iteration": int(selected_run["iteration"]),
            "selected_source": str(selected_run["source"]),
            "selected_quality": str(selected_quality["quality_label"]),
            "goal_met": bool(selected_quality["goal_met"]),
            "attempted_sources": attempted_summary,
        }
        update_job_record(
            job_id,
            status="completed",
            results=results,
            shortlist=shortlist,
            resume_source=selected_run["source"],
            started_at=started_at.isoformat(),
            completed_at=finished_at.isoformat(),
            metrics=metrics,
            agent_summary=agent_summary,
            connector_id=selected_run.get("connector_id"),
        )
        add_job_event(
            job_id,
            "shortlist",
            "completed",
            f"Generated {len(shortlist)} shortlisted candidate(s) from {len(results)} ranked resume(s).",
        )
        add_job_decision(
            job_id,
            stage="evaluate",
            observation=(
                f"Final source {selected_run['source']} produced "
                f"{selected_quality['shortlisted_count']} shortlisted out of {selected_quality['candidate_count']}."
            ),
            decision="Finalize job output and trigger optional notifications.",
            action="complete_job",
            outcome="Ranking pipeline completed successfully.",
            metadata={
                "selected_source": selected_run["source"],
                "quality_label": selected_quality["quality_label"],
                "goal_met": selected_quality["goal_met"],
            },
        )

        if notify_email:
            add_job_event(job_id, "email_notification", "running", f"Sending shortlist email to {notify_email}.")
            try:
                detail = send_shortlist_email(
                    notify_email,
                    job_id,
                    job_description,
                    shortlist,
                    email_note=email_note,
                )
                update_job_record(job_id, email_status="sent", email_detail=detail)
                add_job_event(job_id, "email_notification", "completed", detail)
                add_job_decision(
                    job_id,
                    stage="act",
                    observation=f"Shortlist ready for delivery to {notify_email}.",
                    decision="Send notification email.",
                    action="email_shortlist",
                    outcome="Email sent successfully.",
                )
            except Exception as email_error:
                detail = f"Could not send email: {email_error}"
                update_job_record(job_id, email_status="failed", email_detail=detail)
                add_job_event(job_id, "email_notification", "failed", detail)
                add_job_decision(
                    job_id,
                    stage="act",
                    observation=f"Email delivery to {notify_email} failed.",
                    decision="Mark notification failure and keep results available in dashboard.",
                    action="email_shortlist",
                    outcome=detail,
                )
        else:
            update_job_record(job_id, email_status="not_requested", email_detail="No email requested.")
            add_job_decision(
                job_id,
                stage="act",
                observation="No notify_email provided for this job.",
                decision="Skip notification step.",
                action="none",
                outcome="Results available in dashboard only.",
            )

        refreshed_job = get_job_record(job_id, include_private=True) or {}
        refreshed_metrics = dict(refreshed_job.get("metrics") or metrics)
        refreshed_metrics["email_requested"] = bool(notify_email)
        refreshed_metrics["email_status"] = refreshed_job.get("email_status", "not_requested")
        update_job_record(job_id, metrics=refreshed_metrics)

        logger.info("Job %s completed with %s result(s).", job_id, len(results))
    except Exception as exc:
        finished_at = datetime.now(timezone.utc)
        logger.exception("Job %s failed.", job_id)
        add_job_event(job_id, "job_failed", "failed", str(exc))
        add_job_decision(
            job_id,
            stage="evaluate",
            observation="Agent run terminated due to an exception.",
            decision="Mark job as failed and preserve trace.",
            action="finalize",
            outcome=str(exc),
        )
        update_job_record(
            job_id,
            status="failed",
            results=[],
            shortlist=[],
            error=str(exc),
            completed_at=finished_at.isoformat(),
            metrics={
                "started_at": started_at.isoformat(),
                "completed_at": finished_at.isoformat(),
                "runtime_seconds": round(max(0.0, (finished_at - started_at).total_seconds()), 3),
                "status": "failed",
            },
            agent_summary={
                "mode": "manual" if manual_resume_folder else "autonomous",
                "status": "failed",
                "error": str(exc),
                "iterations": len(attempted_runs),
            },
        )
    finally:
        if manual_resume_folder and manual_resume_folder.exists():
            shutil.rmtree(manual_resume_folder, ignore_errors=True)

        for temp_folder_text in {str(path) for path in connector_temp_folders}:
            temp_folder = Path(temp_folder_text)
            if temp_folder.exists():
                shutil.rmtree(temp_folder, ignore_errors=True)


@app.on_event("startup")
def start_job_scheduler() -> None:
    global SCHEDULER_IS_LEADER

    SAVED_RESUME_DIR.mkdir(parents=True, exist_ok=True)
    AUTO_RESUME_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    init_state_db()
    load_state_from_db()

    if PRELOAD_EMBEDDING_MODEL:
        try:
            load_embedding_model()
            logger.info("Embedding model preloaded on startup.")
        except Exception:
            logger.exception("Embedding model preload failed; lazy loading will be used.")

    if not ENABLE_SCHEDULER:
        logger.warning("Scheduler is disabled via ENABLE_SCHEDULER=false.")
        return

    if JOB_SCHEDULER.running:
        return

    if not acquire_scheduler_lock():
        logger.warning("Scheduler lock is held by another process; this worker will not schedule jobs.")
        return

    SCHEDULER_IS_LEADER = True
    try:
        JOB_SCHEDULER.start()
        sync_state_and_restore()
        JOB_SCHEDULER.add_job(
            sync_state_and_restore,
            trigger="interval",
            seconds=max(10, STATE_SYNC_INTERVAL_SECONDS),
            id="resume_ranker_state_sync",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )
    except Exception:
        SCHEDULER_IS_LEADER = False
        release_scheduler_lock()
        raise

    logger.info("Resume ranking job scheduler started.")


@app.on_event("shutdown")
def stop_job_scheduler() -> None:
    global SCHEDULER_IS_LEADER

    if JOB_SCHEDULER.running:
        JOB_SCHEDULER.shutdown(wait=False)
        logger.info("Resume ranking job scheduler stopped.")

    SCHEDULER_IS_LEADER = False
    release_scheduler_lock()


def load_embedding_model():
    global _model, _tokenizer

    if _tokenizer is not None and _model is not None:
        return _tokenizer, _model

    with _model_lock:
        if _tokenizer is None or _model is None:
            logger.info("Loading embedding model: %s", MODEL_NAME)
            _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
            _model = AutoModel.from_pretrained(MODEL_NAME)
            _model.eval()

    return _tokenizer, _model


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    masked_embeddings = last_hidden_state * mask
    token_counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return masked_embeddings.sum(dim=1) / token_counts


def get_embedding(text: str) -> np.ndarray:
    try:
        tokenizer, model = load_embedding_model()
        text = text[:MAX_TEXT_CHARS]
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
        )

        with torch.no_grad():
            outputs = model(**inputs)

        embedding = mean_pool(outputs.last_hidden_state, inputs["attention_mask"])
        embedding = F.normalize(embedding, p=2, dim=1)
        return embedding[0].cpu().numpy()
    except Exception:
        logger.exception("Embedding failed; falling back to a zero vector.")
        return np.zeros(384)


def extract_text_from_pdf(file_path: Path) -> str:
    text_parts: list[str] = []

    try:
        with fitz.open(str(file_path)) as doc:
            for page in doc:
                page_text = page.get_text() or ""

                if len(page_text.strip()) < 50:
                    try:
                        pix = page.get_pixmap(dpi=200, alpha=False)
                        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                        page_text = pytesseract.image_to_string(image)
                    except pytesseract.pytesseract.TesseractNotFoundError:
                        logger.warning("Tesseract is not installed or not configured; OCR skipped.")
                    except Exception:
                        logger.exception("OCR failed for %s", file_path.name)

                if page_text.strip():
                    text_parts.append(page_text.strip())
    except Exception:
        logger.exception("Could not read PDF: %s", file_path.name)

    return "\n".join(text_parts)


def calculate_similarity(vec1: Iterable[float], vec2: Iterable[float]) -> float:
    first = np.array(vec1)
    second = np.array(vec2)
    norm = np.linalg.norm(first) * np.linalg.norm(second)

    if norm == 0:
        return 0.0

    return float(np.dot(first, second) / norm)


def variant_in_text(variant: str, text: str) -> bool:
    escaped = re.escape(variant).replace(r"\ ", r"\s+")
    pattern = rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def extract_skills(text: str) -> list[str]:
    found = []

    for skill, variants in SKILLS_DB.items():
        if any(variant_in_text(variant, text) for variant in variants):
            found.append(skill)

    return sorted(set(found))


def has_skill(skill: str, resume_skills: set[str]) -> bool:
    return skill in resume_skills or bool(RELATED_SKILLS.get(skill, set()) & resume_skills)


def skill_match_score(jd_text: str, jd_skills: list[str], resume_skills: list[str]) -> float:
    resume_skill_set = set(resume_skills)
    total = 0
    max_score = 0

    for skill in jd_skills:
        variants = SKILLS_DB.get(skill, [skill])
        mention_count = sum(len(re.findall(re.escape(variant), jd_text, flags=re.IGNORECASE)) for variant in variants)
        weight = max(1, mention_count)
        max_score += weight

        if has_skill(skill, resume_skill_set):
            total += weight

    return total / max_score if max_score else 0.0


def get_missing_skills(jd_skills: list[str], resume_skills: list[str]) -> list[str]:
    resume_skill_set = set(resume_skills)
    return [skill for skill in jd_skills if not has_skill(skill, resume_skill_set)]


def clamp_score(value: float) -> float:
    return max(0.0, min(1.0, value))


def calculate_interest_score(
    resume_text: str,
    matched_skills: list[str],
    missing_skills: list[str],
    jd_skills: list[str],
) -> float:
    text = resume_text.lower()
    score = 0.35

    if re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", resume_text):
        score += 0.12

    if re.search(r"\+?\d[\d\s().-]{8,}\d", resume_text):
        score += 0.08

    if "linkedin" in text:
        score += 0.08

    if "github" in text or "portfolio" in text:
        score += 0.08

    if any(signal in text for signal in ["project", "internship", "experience", "certification"]):
        score += 0.12

    skill_denominator = max(1, len(jd_skills))
    skill_fit = len(matched_skills) / skill_denominator
    score += skill_fit * 0.22
    score -= min(0.18, len(missing_skills) * 0.03)

    return clamp_score(score)


def simulate_candidate_engagement(
    file_name: str,
    job_description: str,
    matched_skills: list[str],
    missing_skills: list[str],
    interest_score: float,
) -> dict:
    matched_text = ", ".join(matched_skills[:4]) if matched_skills else "your background"
    missing_text = ", ".join(missing_skills[:3]) if missing_skills else "no major required skills"

    if interest_score >= 0.75:
        response = "Likely interested. Profile has strong contact signals and clear alignment with the role."
    elif interest_score >= 0.55:
        response = "Possibly interested. Profile is relevant, but a recruiter should confirm availability and motivation."
    else:
        response = "Lower engagement confidence. Recruiter outreach may need extra context about role fit and growth path."

    return {
        "candidate": file_name,
        "outreach_message": (
            f"Hi, your profile looks aligned with this role, especially around {matched_text}. "
            "Would you be open to a short conversation about the opportunity?"
        ),
        "simulated_response": response,
        "engagement_reason": f"Matched strengths: {matched_text}. Skill gaps to clarify: {missing_text}.",
        "jd_context": job_description[:240],
    }


def calculate_combined_score(match_score: float, interest_score: float) -> float:
    return clamp_score((MATCH_SCORE_WEIGHT * match_score) + (INTEREST_SCORE_WEIGHT * interest_score))


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = (raw_text or "").strip()
    if not text:
        return None

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None

    candidate = text[start : end + 1]
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def call_ollama(prompt: str, system_prompt: str | None = None) -> str:
    payload: dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
    }

    if system_prompt:
        payload["system"] = system_prompt

    request = UrlRequest(
        f"{OLLAMA_BASE_URL}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request, timeout=OLLAMA_TIMEOUT_SECONDS) as response:  # noqa: S310
        body = response.read().decode("utf-8")

    parsed = json.loads(body)
    text = str(parsed.get("response", "")).strip()
    if not text:
        raise RuntimeError("Ollama returned an empty response.")
    return text


def call_gemini(prompt: str, system_prompt: str | None = None) -> str:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is missing.")

    payload: dict[str, Any] = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt}],
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 512,
        },
    }

    if system_prompt:
        payload["system_instruction"] = {"parts": [{"text": system_prompt}]}

    request = UrlRequest(
        f"{GEMINI_BASE_URL}/{GEMINI_API_VERSION}/models/{GEMINI_MODEL}:generateContent",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": GEMINI_API_KEY,
        },
        method="POST",
    )

    with urlopen(request, timeout=GEMINI_TIMEOUT_SECONDS) as response:  # noqa: S310
        body = response.read().decode("utf-8")

    parsed = json.loads(body)
    candidates = parsed.get("candidates") or []

    if not candidates:
        finish_reason = str((parsed.get("promptFeedback") or {}).get("blockReason", "")).strip()
        if finish_reason:
            raise RuntimeError(f"Gemini blocked the prompt: {finish_reason}")
        raise RuntimeError("Gemini returned no candidates.")

    parts = candidates[0].get("content", {}).get("parts", [])
    text = "\n".join(str(part.get("text", "")).strip() for part in parts if part.get("text")).strip()

    if not text:
        raise RuntimeError("Gemini returned an empty response.")

    return text


def call_llm(prompt: str, system_prompt: str | None = None) -> tuple[str, str]:
    if LLM_BACKEND == "ollama":
        return call_ollama(prompt, system_prompt=system_prompt), OLLAMA_MODEL

    if LLM_BACKEND == "gemini":
        return call_gemini(prompt, system_prompt=system_prompt), GEMINI_MODEL

    raise RuntimeError("LLM backend is disabled.")


def normalize_interest_label(value: str | None) -> str:
    label = (value or "").strip().lower()
    if label in {"high", "medium", "low"}:
        return label
    return "medium"


def interest_score_from_label(label: str) -> float:
    if label == "high":
        return 0.85
    if label == "low":
        return 0.35
    return 0.6


def llm_interest_adjustment(label: str) -> float:
    max_adjustment = max(0.0, min(0.2, float(LLM_SCORE_ADJUSTMENT_MAX)))

    if label == "high":
        return max_adjustment
    if label == "low":
        return -max_adjustment
    return 0.0


def build_llm_insight_prompt(
    job_description: str,
    resume_excerpt: str,
    matched_skills: list[str],
    missing_skills: list[str],
    combined_score: float,
) -> str:
    matched = ", ".join(matched_skills[:8]) if matched_skills else "none"
    missing = ", ".join(missing_skills[:8]) if missing_skills else "none"

    return (
        "You are a senior recruiter evaluating a candidate and writing natural human notes.\n"
        "Return ONLY valid JSON with keys:\n"
        "interest_label, interest_reason, candidate_reply, match_explanation.\n"
        "Hard requirements:\n"
        "- interest_label must be one of: high, medium, low\n"
        "- interest_reason: <= 28 words, plain and natural\n"
        "- candidate_reply: 1-2 sentences, first-person, slightly informal, realistic human tone\n"
        "- match_explanation: 2 short recruiter-style sentences (strengths + small gap if any)\n"
        "- Do not sound robotic. Avoid phrases like 'as an AI' or overly formal wording.\n"
        "- Only use facts present in the provided resume/job text. Do not invent experience.\n\n"
        f"Job Description:\n{job_description[:1200]}\n\n"
        f"Resume Excerpt:\n{resume_excerpt[:LLM_MAX_RESUME_CHARS]}\n\n"
        f"Matched Skills: {matched}\n"
        f"Missing Skills: {missing}\n"
        f"Current Combined Score: {combined_score:.4f}\n"
    )


def generate_llm_insight(
    job_description: str,
    resume_excerpt: str,
    matched_skills: list[str],
    missing_skills: list[str],
    combined_score: float,
) -> dict | None:
    if not LLM_ENABLED:
        return None

    try:
        prompt = build_llm_insight_prompt(
            job_description,
            resume_excerpt,
            matched_skills,
            missing_skills,
            combined_score,
        )
        raw_text, active_model = call_llm(prompt, system_prompt="Respond with strict JSON only.")
        payload = extract_json_object(raw_text) or {}
        interest_label = normalize_interest_label(str(payload.get("interest_label", "medium")))
        interest_reason = re.sub(r"\s+", " ", str(payload.get("interest_reason", "")).strip())
        candidate_reply = re.sub(r"\s+", " ", str(payload.get("candidate_reply", "")).strip())
        match_explanation = re.sub(r"\s+", " ", str(payload.get("match_explanation", "")).strip())

        if not candidate_reply:
            candidate_reply = "I would like to learn more about the role and team before deciding."

        if not match_explanation:
            match_explanation = "The profile has relevant alignment, but a recruiter should verify role fit details."

        if not interest_reason:
            interest_reason = "Interest level was estimated from experience alignment and profile signals."

        # Keep UI outputs concise and human-readable.
        interest_reason = interest_reason[:220].strip()
        candidate_reply = candidate_reply[:260].strip()
        match_explanation = match_explanation[:320].strip()

        return {
            "provider": LLM_BACKEND,
            "model": active_model,
            "interest_label": interest_label,
            "interest_score": round(interest_score_from_label(interest_label), 4),
            "interest_reason": interest_reason,
            "candidate_reply": candidate_reply,
            "match_explanation": match_explanation,
        }
    except Exception as exc:
        logger.warning("LLM insight generation failed: %s", exc)
        return None


def generate_reason(similarity: float, skill_score: float, matched: list[str], missing: list[str]) -> str:
    parts = []

    if skill_score >= 0.7:
        parts.append("Strong skill alignment.")
    elif skill_score >= 0.4:
        parts.append("Moderate skill match.")
    else:
        parts.append("Low skill relevance.")

    if similarity >= 0.6:
        parts.append("Resume closely matches the job description.")
    elif similarity >= 0.4:
        parts.append("Moderate semantic relevance.")
    else:
        parts.append("Low semantic similarity.")

    if matched:
        parts.append(f"Matched skills: {', '.join(matched)}.")

    if missing:
        parts.append(f"Missing skills: {', '.join(missing)}.")

    return " ".join(parts)


def enrich_results_with_llm(job_description: str, results: list[dict]) -> None:
    if not LLM_ENABLED:
        return

    max_candidates = max(0, min(LLM_INSIGHTS_MAX_CANDIDATES, len(results)))
    for index in range(max_candidates):
        result = results[index]
        resume_excerpt = str(result.get("_resume_excerpt", "")).strip()
        if not resume_excerpt:
            continue

        insight = generate_llm_insight(
            job_description,
            resume_excerpt,
            list(result.get("matched_skills") or []),
            list(result.get("missing_skills") or []),
            float(result.get("combined_score", result.get("final_score", 0.0))),
        )

        if not insight:
            continue

        result["ai_insight"] = insight
        result["reason"] = f"{result.get('reason', '').strip()} {insight.get('match_explanation', '').strip()}".strip()

        if LLM_SCORE_ADJUSTMENT_ENABLED:
            label = normalize_interest_label(str(insight.get("interest_label", "medium")))
            requested_adjustment = llm_interest_adjustment(label)
            base_interest = float(result.get("interest_score", 0.0))
            adjusted_interest = clamp_score(base_interest + requested_adjustment)
            applied_adjustment = adjusted_interest - base_interest
            match_score = float(result.get("match_score", 0.0))
            adjusted_combined = calculate_combined_score(match_score, adjusted_interest)

            result["interest_score_base"] = round(base_interest, 4)
            result["interest_score"] = round(float(adjusted_interest), 4)
            result["combined_score"] = round(float(adjusted_combined), 4)
            result["final_score"] = round(float(adjusted_combined), 4)
            result["llm_interest_adjustment"] = round(float(applied_adjustment), 4)

            insight["interest_adjustment"] = round(float(applied_adjustment), 4)

        engagement = dict(result.get("engagement") or {})
        engagement["simulated_response"] = insight.get("candidate_reply", engagement.get("simulated_response", ""))
        engagement["engagement_reason"] = insight.get("interest_reason", engagement.get("engagement_reason", ""))
        engagement["interest_label"] = insight.get("interest_label")
        engagement["source"] = f"{insight.get('provider')}:{insight.get('model')}"
        result["engagement"] = engagement


def apply_shortlist_flags(results: list[dict]) -> None:
    shortlisted_count = 0

    for result in results:
        ranking_score = result.get("combined_score", result.get("final_score", 0.0))
        is_qualified = ranking_score > SHORTLIST_MIN_SCORE
        is_shortlisted = is_qualified and shortlisted_count < SHORTLIST_LIMIT
        result["shortlisted"] = is_shortlisted

        if is_shortlisted:
            shortlisted_count += 1
            result["reason"] = f"{result.get('reason', '').strip()} Selected for shortlist.".strip()


def rank_resumes(job_description: str, folder: str | Path) -> list[dict]:
    folder_path = Path(folder)
    jd_embedding = get_embedding(job_description)
    jd_skills = extract_skills(job_description)
    results = []

    for file_path in sorted(folder_path.iterdir()):
        if file_path.suffix.lower() != ".pdf" or not file_path.is_file():
            continue

        text = extract_text_from_pdf(file_path)
        if not text.strip():
            results.append(
                {
                    "file": file_path.name,
                    "final_score": 0.0,
                    "match_score": 0.0,
                    "interest_score": 0.0,
                    "combined_score": 0.0,
                    "similarity_score": 0.0,
                    "skill_score": 0.0,
                    "matched_skills": [],
                    "missing_skills": jd_skills,
                    "shortlisted": False,
                    "engagement": {},
                    "reason": "No readable resume text was found.",
                }
            )
            continue

        resume_embedding = get_embedding(text)
        similarity = calculate_similarity(jd_embedding, resume_embedding)
        resume_skills = extract_skills(text)
        skill_score = skill_match_score(job_description, jd_skills, resume_skills)
        match_score = (0.6 * similarity) + (0.4 * skill_score)
        matched = sorted(skill for skill in jd_skills if has_skill(skill, set(resume_skills)))
        missing = get_missing_skills(jd_skills, resume_skills)
        interest_score = calculate_interest_score(text, matched, missing, jd_skills)
        combined_score = calculate_combined_score(match_score, interest_score)
        engagement = simulate_candidate_engagement(
            file_path.name,
            job_description,
            matched,
            missing,
            interest_score,
        )

        results.append(
            {
                "file": file_path.name,
                "final_score": round(float(combined_score), 4),
                "match_score": round(float(match_score), 4),
                "interest_score": round(float(interest_score), 4),
                "combined_score": round(float(combined_score), 4),
                "similarity_score": round(float(similarity), 4),
                "skill_score": round(float(skill_score), 4),
                "matched_skills": matched,
                "missing_skills": missing,
                "shortlisted": False,
                "engagement": engagement,
                "reason": generate_reason(similarity, skill_score, matched, missing),
                "_resume_excerpt": text[:LLM_MAX_RESUME_CHARS],
            }
        )

    results.sort(key=lambda item: item["combined_score"], reverse=True)
    enrich_results_with_llm(job_description, results)
    if LLM_SCORE_ADJUSTMENT_ENABLED:
        results.sort(key=lambda item: item["combined_score"], reverse=True)
    apply_shortlist_flags(results)

    for result in results:
        result.pop("_resume_excerpt", None)

    return results


def sanitize_filename(filename: str | None) -> str:
    original_name = Path(filename or "resume.pdf").name
    suffix = Path(original_name).suffix.lower()

    if suffix != ".pdf":
        raise HTTPException(status_code=400, detail=f"{original_name} is not a PDF file.")

    stem = Path(original_name).stem
    stem = re.sub(r"[^A-Za-z0-9._ -]+", "_", stem)
    stem = re.sub(r"\s+", "_", stem).strip("._- ")
    stem = stem[:80] or "resume"
    return f"{stem}.pdf"


def unique_path(folder: Path, filename: str) -> Path:
    candidate = folder / filename
    stem = candidate.stem
    suffix = candidate.suffix
    counter = 2

    while candidate.exists():
        candidate = folder / f"{stem}_{counter}{suffix}"
        counter += 1

    return candidate


async def save_upload(file: UploadFile, folder: Path) -> str:
    safe_name = sanitize_filename(file.filename)
    destination = unique_path(folder, safe_name)
    size = 0
    first_bytes = b""

    try:
        with destination.open("wb") as buffer:
            while chunk := await file.read(1024 * 1024):
                if not first_bytes:
                    first_bytes = chunk[:5]

                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"{safe_name} is larger than the {MAX_UPLOAD_MB} MB upload limit.",
                    )

                buffer.write(chunk)
    finally:
        await file.close()

    if not first_bytes.startswith(b"%PDF"):
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"{safe_name} is not a valid PDF.")

    return destination.name


@app.post("/rank-upload")
async def rank_upload(
    job_description: str = Form(...),
    files: list[UploadFile] = File(...),
    notify_email: str | None = Form(None),
    email_note: str | None = Form(None),
):
    started_at = datetime.now(timezone.utc)
    clean_job_description = job_description.strip()
    normalized_notify_email = normalize_notify_email(notify_email)

    if not clean_job_description:
        raise HTTPException(status_code=400, detail="Job description is required.")

    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one resume PDF.")

    if len(files) > MAX_UPLOAD_FILES:
        raise HTTPException(
            status_code=413,
            detail=f"Upload at most {MAX_UPLOAD_FILES} resume PDFs at a time.",
        )

    UPLOAD_ROOT.mkdir(exist_ok=True)

    try:
        with tempfile.TemporaryDirectory(prefix="rank_", dir=UPLOAD_ROOT) as request_folder:
            request_path = Path(request_folder)
            saved_files = []

            for file in files:
                saved_files.append(await save_upload(file, request_path))

            results = await run_in_threadpool(rank_resumes, clean_job_description, request_path)
            shortlist = build_shortlist(results)

        finished_at = datetime.now(timezone.utc)
        direct_metrics = build_job_metrics(results, shortlist, started_at, finished_at)
        email_status = "not_requested"
        email_detail = "No email requested."

        if normalized_notify_email:
            try:
                detail = send_shortlist_email(
                    normalized_notify_email,
                    f"instant-{uuid4().hex[:8]}",
                    clean_job_description,
                    shortlist,
                    email_note=email_note,
                )
                email_status = "sent"
                email_detail = detail
            except Exception as email_error:
                email_status = "failed"
                email_detail = f"Could not send email: {email_error}"

        return {
            "ranked_resumes": results,
            "processed_files": saved_files,
            "email_status": email_status,
            "email_detail": email_detail,
            "metrics": direct_metrics,
        }
    except HTTPException:
        raise
    except Exception:
        logger.exception("Resume ranking request failed.")
        raise HTTPException(status_code=500, detail="Failed to rank resumes.")


@app.get("/connectors")
def get_connectors():
    refresh_state_cache()
    ensure_default_connector()
    return {
        "connectors": list_connector_records(),
        "supported_connector_types": sorted(SUPPORTED_CONNECTOR_TYPES),
    }


@app.get("/connector/{connector_id}")
def get_connector(connector_id: str):
    refresh_state_cache()
    normalized_connector_id = normalize_connector_id(connector_id)
    connector = get_connector_record(normalized_connector_id) if normalized_connector_id else None
    if not connector:
        raise HTTPException(status_code=404, detail="Connector not found.")
    return connector


@app.get("/connector/{connector_id}/inventory")
def get_connector_resume_inventory(connector_id: str):
    refresh_state_cache()
    return get_connector_inventory(connector_id)


@app.post("/connectors")
def create_connector(request: ConnectorRequest):
    refresh_state_cache()
    connector = create_connector_record(request)
    return {"connector": connector}


@app.delete("/connector/{connector_id}")
def delete_connector(connector_id: str):
    refresh_state_cache()
    normalized_connector_id = normalize_connector_id(connector_id)
    if not normalized_connector_id:
        raise HTTPException(status_code=400, detail="connector_id is required.")
    deleted = remove_connector(normalized_connector_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Connector not found.")
    return {"deleted": deleted}


@app.post("/agent-automation")
def create_agent_automation(request: AutomationRequest):
    refresh_state_cache()
    automation = create_automation_record(request)
    return {
        "automation_id": automation["automation_id"],
        "status": automation["status"],
        "schedule_type": automation["schedule_type"],
        "next_run_at": automation["next_run_at"],
    }


@app.get("/automations")
def get_automations():
    refresh_state_cache()
    return {"automations": list_automation_records()}


@app.get("/automation/{automation_id}")
def get_automation(automation_id: str):
    refresh_state_cache()
    automation = get_automation_record(automation_id)
    if not automation:
        raise HTTPException(status_code=404, detail="Automation not found.")
    return automation


@app.post("/automation/{automation_id}/pause")
def pause_automation(automation_id: str):
    refresh_state_cache()
    return pause_automation_record(automation_id)


@app.post("/automation/{automation_id}/resume")
def resume_automation(automation_id: str):
    refresh_state_cache()
    return resume_automation_record(automation_id)


@app.post("/automation/{automation_id}/run-now")
def run_automation_now(automation_id: str):
    refresh_state_cache()
    automation = get_automation_record(automation_id, include_private=True)
    if not automation:
        raise HTTPException(status_code=404, detail="Automation not found.")

    job = schedule_job_record(
        automation["job_description"],
        datetime.now(timezone.utc),
        connector_id=automation.get("connector_id"),
        automation_id=automation_id,
        notify_email=automation.get("notify_email"),
        email_note=automation.get("email_note"),
    )

    with AUTOMATIONS_LOCK:
        if automation_id in AUTOMATIONS:
            AUTOMATIONS[automation_id]["last_job_id"] = job["job_id"]
            AUTOMATIONS[automation_id]["last_run_at"] = now_utc_iso()
            AUTOMATIONS[automation_id]["updated_at"] = now_utc_iso()

    save_automation_state(automation_id)
    return {"job_id": job["job_id"], "automation_id": automation_id}


@app.delete("/automation/{automation_id}")
def delete_automation(automation_id: str):
    refresh_state_cache()
    deleted = remove_automation_record(automation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Automation not found.")
    return {"deleted": deleted}


async def create_json_job(request: Request) -> dict:
    refresh_state_cache()
    try:
        payload = await request.json()
        scheduled_request = ScheduledJobRequest(**payload)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid job request body.")

    clean_job_description = scheduled_request.job_description.strip()

    if not clean_job_description:
        raise HTTPException(status_code=400, detail="Job description is required.")

    normalized_connector_id = normalize_connector_id(scheduled_request.connector_id)
    if normalized_connector_id and not get_connector_record(normalized_connector_id):
        raise HTTPException(status_code=404, detail=f"Connector '{normalized_connector_id}' not found.")

    normalized_notify_email = normalize_notify_email(scheduled_request.notify_email)
    run_at = normalize_run_at(scheduled_request.run_at)
    job = schedule_job_record(
        clean_job_description,
        run_at,
        connector_id=normalized_connector_id,
        notify_email=normalized_notify_email,
        email_note=scheduled_request.email_note,
    )
    return {"job_id": job["job_id"]}


async def create_upload_job(request: Request) -> dict:
    refresh_state_cache()
    form = await request.form()
    clean_job_description = str(form.get("job_description", "")).strip()
    run_at = parse_run_at(form.get("run_at"))
    normalize_connector_id(form.get("connector_id"))
    normalized_notify_email = normalize_notify_email(form.get("notify_email"))
    email_note = str(form.get("email_note", "")).strip()
    files = [
        value
        for key, value in form.multi_items()
        if key == "files" and hasattr(value, "filename") and hasattr(value, "read")
    ]

    if not clean_job_description:
        raise HTTPException(status_code=400, detail="Job description is required.")

    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one resume PDF.")

    if len(files) > MAX_UPLOAD_FILES:
        raise HTTPException(
            status_code=413,
            detail=f"Upload at most {MAX_UPLOAD_FILES} resume PDFs at a time.",
        )

    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    resume_folder = Path(tempfile.mkdtemp(prefix="job_", dir=UPLOAD_ROOT))
    saved_files = []

    try:
        for file in files:
            saved_files.append(await save_upload(file, resume_folder))

        job = schedule_job_record(
            clean_job_description,
            run_at,
            resume_folder=resume_folder,
            uploaded_files=saved_files,
            notify_email=normalized_notify_email,
            email_note=email_note,
        )
        return {"job_id": job["job_id"]}
    except Exception:
        shutil.rmtree(resume_folder, ignore_errors=True)
        raise


@app.post("/create-job")
async def create_job(request: Request):
    content_type = request.headers.get("content-type", "").lower()

    if content_type.startswith("multipart/form-data"):
        return await create_upload_job(request)

    return await create_json_job(request)


@app.post("/schedule-job")
def schedule_job(request: ScheduledJobRequest):
    refresh_state_cache()
    clean_job_description = request.job_description.strip()

    if not clean_job_description:
        raise HTTPException(status_code=400, detail="Job description is required.")

    normalized_connector_id = normalize_connector_id(request.connector_id)
    if normalized_connector_id and not get_connector_record(normalized_connector_id):
        raise HTTPException(status_code=404, detail=f"Connector '{normalized_connector_id}' not found.")

    normalized_notify_email = normalize_notify_email(request.notify_email)
    run_at = normalize_run_at(request.run_at)
    job = schedule_job_record(
        clean_job_description,
        run_at,
        connector_id=normalized_connector_id,
        notify_email=normalized_notify_email,
        email_note=request.email_note,
    )
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "run_at": job["run_at"],
    }


@app.post("/agent-run")
def run_auto_fetch_agent(request: JobRequest):
    refresh_state_cache()
    clean_job_description = request.job_description.strip()

    if not clean_job_description:
        raise HTTPException(status_code=400, detail="Job description is required.")

    normalized_connector_id = normalize_connector_id(request.connector_id)
    if normalized_connector_id and not get_connector_record(normalized_connector_id):
        raise HTTPException(status_code=404, detail=f"Connector '{normalized_connector_id}' not found.")

    normalized_notify_email = normalize_notify_email(request.notify_email)
    job = schedule_job_record(
        clean_job_description,
        datetime.now(timezone.utc),
        connector_id=normalized_connector_id,
        notify_email=normalized_notify_email,
        email_note=request.email_note,
    )
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "resume_source": job["resume_source"],
    }


@app.get("/jobs")
def get_jobs():
    refresh_state_cache()
    return {"jobs": list_job_records()}


@app.get("/job/{job_id}")
def get_job(job_id: str):
    refresh_state_cache()
    job = get_job_record(job_id)

    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    return job


@app.get("/job/{job_id}/timeline")
def get_job_timeline(job_id: str):
    refresh_state_cache()
    job = get_job_record(job_id)

    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    return {
        "job_id": job_id,
        "agent_decisions": job.get("agent_decisions") or [],
        "agent_trace": job.get("agent_trace") or [],
    }


@app.get("/agent/impact")
def get_agent_impact():
    refresh_state_cache()
    impact = build_system_impact(list_job_records())
    return {"impact": impact}


@app.get("/agent/resumes")
def get_agent_resumes(connector_id: str | None = None):
    refresh_state_cache()
    return get_connector_inventory(connector_id)


@app.post("/rank")
def rank(request: JobRequest):
    refresh_state_cache()
    started_at = datetime.now(timezone.utc)
    clean_job_description = request.job_description.strip()
    normalized_connector_id = normalize_connector_id(request.connector_id)
    normalized_notify_email = normalize_notify_email(request.notify_email)

    if not clean_job_description:
        raise HTTPException(status_code=400, detail="Job description is required.")
    connector_temp_folder: Path | None = None

    if normalized_connector_id:
        if not get_connector_record(normalized_connector_id):
            raise HTTPException(status_code=404, detail=f"Connector '{normalized_connector_id}' not found.")
        resume_folder, should_cleanup_connector_folder, source_inventory = fetch_resumes_from_connector(
            normalized_connector_id
        )
        if should_cleanup_connector_folder:
            connector_temp_folder = resume_folder
    else:
        if not SAVED_RESUME_DIR.exists():
            raise HTTPException(status_code=404, detail="The resumes folder does not exist.")
        resume_folder = SAVED_RESUME_DIR
        source_inventory = {
            "source": "resumes",
            "folder": str(SAVED_RESUME_DIR),
            "count": len([path for path in SAVED_RESUME_DIR.iterdir() if path.suffix.lower() == ".pdf"]),
        }

    try:
        results = rank_resumes(clean_job_description, resume_folder)
        shortlist = build_shortlist(results)
    finally:
        if connector_temp_folder and connector_temp_folder.exists():
            shutil.rmtree(connector_temp_folder, ignore_errors=True)

    finished_at = datetime.now(timezone.utc)
    direct_metrics = build_job_metrics(results, shortlist, started_at, finished_at, source_inventory.get("count"))
    email_status = "not_requested"
    email_detail = "No email requested."

    if normalized_notify_email:
        try:
            detail = send_shortlist_email(
                normalized_notify_email,
                f"direct-{uuid4().hex[:8]}",
                clean_job_description,
                shortlist,
                email_note=request.email_note,
            )
            email_status = "sent"
            email_detail = detail
        except Exception as email_error:
            email_status = "failed"
            email_detail = f"Could not send email: {email_error}"

    return {
        "ranked_resumes": results,
        "email_status": email_status,
        "email_detail": email_detail,
        "resume_source": source_inventory.get("source"),
        "resume_count": source_inventory.get("count"),
        "metrics": direct_metrics,
    }


@app.get("/health")
def health():
    refresh_state_cache()
    llm_configured = (
        LLM_BACKEND == "ollama"
        or (LLM_BACKEND == "gemini" and bool(GEMINI_API_KEY))
        or LLM_BACKEND == "none"
    )
    active_llm_model = ""
    if LLM_ENABLED and LLM_BACKEND == "ollama":
        active_llm_model = OLLAMA_MODEL
    elif LLM_ENABLED and LLM_BACKEND == "gemini":
        active_llm_model = GEMINI_MODEL

    return {
        "status": "ok",
        "agent_framework": "connector_automation_pipeline",
        "auto_resume_count": get_auto_resume_inventory()["count"],
        "connector_count": len(list_connector_records()),
        "automation_count": len(list_automation_records()),
        "email_notifications": bool(SMTP_HOST and SMTP_FROM_EMAIL),
        "scheduler_enabled": ENABLE_SCHEDULER,
        "scheduler_leader": SCHEDULER_IS_LEADER,
        "scheduler_running": JOB_SCHEDULER.running,
        "state_db": str(STATE_DB_PATH),
        "llm_enabled": LLM_ENABLED,
        "llm_backend": LLM_BACKEND,
        "llm_model": active_llm_model,
        "llm_configured": llm_configured,
        "llm_score_adjustment_enabled": LLM_SCORE_ADJUSTMENT_ENABLED,
        "llm_score_adjustment_max": LLM_SCORE_ADJUSTMENT_MAX,
        "agent_min_shortlist_target": AGENT_MIN_SHORTLIST_TARGET,
        "agent_min_acceptable_top_score": AGENT_MIN_ACCEPTABLE_TOP_SCORE,
        "agent_max_source_iterations": AGENT_MAX_SOURCE_ITERATIONS,
    }


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/style.css")
def stylesheet():
    return FileResponse(BASE_DIR / "style.css", media_type="text/css")


@app.get("/script.js")
def javascript():
    return FileResponse(BASE_DIR / "script.js", media_type="application/javascript")
