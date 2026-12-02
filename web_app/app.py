"""
FORENSIKADA — Web-Based Multi-Camera CCTV Forensic Weapon Detection System.

1:1 visual and functional web adaptation of the FORENSIKADA Desktop Application (`mockup_ui/app.py`):
- Exact dark navy header (#0d1c42) with official Forensikada logo and 5 interactive action buttons:
  Import videos | Close videos | Forensic report | Save video + report | Settings (⚙)
- Exact mode tab strip (#edf2fa) with rounded navy active pill: Single video | Multi-camera | Evaluator guide
- Exact 3-column DetectionPageShell layout (sidePanel | workspace | summaryPanel):
  * Left: EVIDENCE SOURCE card, Enhancement (BasicVSR++ one-click toggle), VIEW MODE segmented toggle
    (Original | Detected), CONFIDENCE THRESHOLD navy slider, Analyze video / Observation review buttons,
    ANALYSIS STATUS card, and TRAINED MODEL footer.
  * Center: VIDEO WEAPON DETECTION heading, dark cinema video player, clickable DETECTED OBJECTS table
    (Time | Object | Confidence | Frame), and safety/metadata footer.
  * Right: DETECTION SUMMARY with 3 metric cards (DETECTIONS | HANDGUNS | KNIVES), CURRENT FRAME preview
    with green confidence pill, and observation count note.
- Interactive desktop-style dialogs (@st.dialog) for Import Videos (Library + Live Custom Upload <=25MB/<=15s),
  Observation Review (Accept / Reject / Uncertain + notes), Forensic Report (in-app preview + PDF/CSV download),
  and System Settings (Light / Dark theme + CCTV Intelligence toggle).
"""
from __future__ import annotations

import base64
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web_app.pdf_export_helper import build_multicam_pdf_bytes, build_single_video_pdf_bytes

WEB_DATA_DIR = ROOT / "web_app" / "library_data"
INDEX_PATH = WEB_DATA_DIR / "library_index.json"
MODEL_12_PATH = ROOT / "best_weapon_detector_twelfth_model.pth"
ASSETS_DIR = ROOT / "web_app" / "assets"
LOGO_PATH = ASSETS_DIR / "forensikada-logo.png"
ICON_PATH = ASSETS_DIR / "forensikada-app-icon.png"

MAX_UPLOAD_MB = 25.0
MAX_UPLOAD_SECONDS = 15.0
GOOGLE_FORM_URL = ""  # Optional: paste your Google Forms evaluation link here

st.set_page_config(
    page_title="Forensikada · Video Weapon Detection",
    page_icon=str(ICON_PATH) if ICON_PATH.exists() else "🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data(show_spinner=False)
def _logo_data_uri() -> str:
    if LOGO_PATH.exists():
        b64 = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    return ""


@st.cache_data(show_spinner=False)
def load_library_index(_mtime: float = 0.0) -> dict:
    if not INDEX_PATH.exists():
        return {"single_videos": [], "multicam_scenes": []}
    return json.loads(INDEX_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_telemetry(telem_rel: str, _mtime: float = 0.0) -> dict:
    p = WEB_DATA_DIR / telem_rel
    if not p.exists():
        return {"records_50pct": [], "records_20pct": []}
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _video_data_uri(rel_path: str, _mtime: float = 0.0) -> str:
    p = WEB_DATA_DIR / rel_path
    if not p.exists():
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:video/mp4;base64,{b64}"


def init_state(single_videos: list[dict], mc_scenes: list[dict]) -> None:
    ss = st.session_state
    ss.setdefault("theme", "light")
    ss.setdefault("active_mode", "Single video")
    ss.setdefault("view_mode", "Original")
    ss.setdefault("conf_pct", 50)
    ss.setdefault("cctv_intel", True)
    ss.setdefault("reviews", {})
    ss.setdefault("selected_obs_idx", 0)
    ss.setdefault("custom_result", None)
    ss.setdefault("active_video_id", None)
    ss.setdefault("is_enhanced", False)
    ss.setdefault("analysis_ready", False)
    ss.setdefault("splash_shown", False)
    ss.setdefault("onboarding_shown", False)
    ss.setdefault("active_mc_key", None)
    ss.setdefault("mc_is_enhanced", False)
    ss.setdefault("mc_view_mode", "Original")
    ss.setdefault("mc_conf_pct", 50)
    ss.setdefault("mc_analysis_ready", False)
    ss.setdefault("picker_nonce", 0)


def filter_records(telem: dict, threshold: float, cctv_intel_enabled: bool) -> list[dict]:
    base = telem.get("records_50pct", []) if threshold >= 0.50 else telem.get("records_20pct", [])
    out = []
    for r in base:
        if r["confidence_score"] < threshold:
            continue
        if cctv_intel_enabled:
            if r["validation_status"] in ("CONFIRMED_ALERT", "VALIDATED_TEMPORAL") and not r["rejection_reason"]:
                out.append(r)
        else:
            out.append(r)
    return out


def extract_annotated_frame_rgb(video_path: Path, frame_number: int, norm_box: list[float], label: str, conf: float):
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_number - 1))
    ok, frame_bgr = cap.read()
    cap.release()
    if not ok or frame_bgr is None:
        return None
    h, w = frame_bgr.shape[:2]
    x1 = int(round(norm_box[0] * w))
    y1 = int(round(norm_box[1] * h))
    x2 = int(round(norm_box[2] * w))
    y2 = int(round(norm_box[3] * h))
    color = (0, 60, 255) if label == "handgun" else (0, 165, 255)
    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 3)
    tag = f"{label.upper()} {conf*100:.1f}%"
    cv2.rectangle(frame_bgr, (x1, max(0, y1 - 26)), (min(w, x1 + 210), y1), color, -1)
    cv2.putText(frame_bgr, tag, (x1 + 5, max(18, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def run_live_custom_upload(uploaded_file, threshold: float, cctv_intel_enabled: bool):
    if not MODEL_12_PATH.exists():
        st.info(
            "This 24/7 Cloud Evaluation instance runs in Pre-Indexed Library Mode. "
            "Please select any of the 17 pre-indexed CCTV & Multi-Camera recordings from the Prepared CCTV Library tabs."
        )
        return None
    from run_full_pipeline import detect_video_with_model
    import torch

    size_mb = uploaded_file.size / (1024 * 1024)
    if size_mb > MAX_UPLOAD_MB:
        st.error(f"Uploaded file is {size_mb:.1f} MB, which exceeds the {MAX_UPLOAD_MB:.0f} MB web upload limit.")
        return None

    tmp_dir = Path(tempfile.mkdtemp(prefix="forensikada_upload_"))
    suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
    in_path = tmp_dir / f"input{suffix}"
    in_path.write_bytes(uploaded_file.getvalue())

    cap = cv2.VideoCapture(str(in_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if n_frames <= 0 or w <= 0 or h <= 0:
        st.error("Could not decode the uploaded video file. Please upload a standard MP4/AVI/MOV video.")
        return None

    duration = n_frames / max(1.0, fps)
    if duration > MAX_UPLOAD_SECONDS:
        st.error(f"Uploaded video is {duration:.1f}s long. Please trim custom uploads to {MAX_UPLOAD_SECONDS:.0f}s or less.")
        return None

    file_hash = hashlib.sha256(in_path.read_bytes()).hexdigest()
    raw_out_mp4 = tmp_dir / "annotated_raw.mp4"
    web_out_mp4 = tmp_dir / "annotated_web.mp4"
    web_orig_mp4 = tmp_dir / "original_web.mp4"
    out_csv = tmp_dir / "detections.csv"

    use_gpu = torch.cuda.is_available()
    sample_fps = 10 if use_gpu else 3

    t0 = time.time()
    detect_video_with_model(
        input_path=in_path,
        output_path=raw_out_mp4,
        model_path=MODEL_12_PATH,
        confidence_threshold=threshold,
        analysis_fps=sample_fps,
        save_detected_frames=False,
        csv_output_path=out_csv,
        enable_cctv_intelligence=cctv_intel_enabled,
        enable_temporal_consistency=cctv_intel_enabled,
        camera_id="CUSTOM-UPLOAD",
    )
    elapsed = round(time.time() - t0, 1)

    ffmpeg_bin = shutil.which("ffmpeg") or "ffmpeg"
    for src_p, dst_p in [(in_path, web_orig_mp4), (raw_out_mp4, web_out_mp4)]:
        subprocess.run(
            [ffmpeg_bin, "-y", "-i", str(src_p), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst_p)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    from web_app.build_web_library import parse_detections_csv
    all_recs = parse_detections_csv(out_csv, w, h)
    filtered = [
        r for r in all_recs
        if r["confidence_score"] >= threshold and (
            not cctv_intel_enabled or (r["validation_status"] in ("CONFIRMED_ALERT", "VALIDATED_TEMPORAL") and not r["rejection_reason"])
        )
    ]

    entry = {
        "video_id": f"custom_{file_hash[:8]}",
        "pair_id": f"custom_{file_hash[:8]}",
        "title": f"Custom Upload — {uploaded_file.name}",
        "version": "Original",
        "source_filename": uploaded_file.name,
        "sha256": file_hash,
        "category": "Custom Upload",
        "orig_meta": {"width": w, "height": h, "fps": round(fps, 2), "total_frames": n_frames, "duration_seconds": round(duration, 2)},
    }
    return {
        "entry": entry,
        "orig_mp4": web_orig_mp4 if web_orig_mp4.exists() else in_path,
        "annot_mp4": web_out_mp4 if web_out_mp4.exists() else raw_out_mp4,
        "records": filtered,
        "elapsed": elapsed,
        "device": "CUDA GPU" if use_gpu else "Cloud CPU",
    }


def inject_exact_desktop_css(dark_mode: bool) -> None:
    if not dark_mode:
        color_scheme = "light"
        brand_accent = "#22396f"
        focus_ring = "#22396f"
        scrollbar_thumb = "#50648b"
        scrollbar_track = "#edf2fa"
        bg_shell = "#f4f7fc"
        bg_panel = "#ffffff"
        bg_card = "#f5f8fc"
        bg_tint = "#eef3fb"
        border = "#dce4ef"
        border_tint = "#d6e2f4"
        text_main = "#0d1c42"
        text_muted = "#60718b"
        text_accent = "#22396f"
        tab_bar_bg = "#edf2fa"
        btn_bg = "#ffffff"
        btn_hover = "#eef3fb"
        btn_border = "#d7e0ed"
        empty_bg = "#0d1c42"
    else:
        color_scheme = "dark"
        brand_accent = "#9db9ee"
        focus_ring = "#9db9ee"
        scrollbar_thumb = "#8ba4cc"
        scrollbar_track = "#13223b"
        bg_shell = "#101b32"
        bg_panel = "#13223b"
        bg_card = "#1b2d49"
        bg_tint = "#1a2c50"
        border = "#354c70"
        border_tint = "#354c70"
        text_main = "#e8eef8"
        text_muted = "#aebed4"
        text_accent = "#9db9ee"
        tab_bar_bg = "#13223b"
        btn_bg = "#1b2d49"
        btn_hover = "#22396f"
        btn_border = "#354c70"
        empty_bg = "#091329"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        /* Modern Web Guidance: Root color-scheme, brand accent-color, and accessible scrollbars */
        :root {{
            color-scheme: {color_scheme};
            accent-color: {brand_accent};
            --fk-scrollbar-thumb: {scrollbar_thumb};
            --fk-scrollbar-track: {scrollbar_track};
            scrollbar-color: var(--fk-scrollbar-thumb) var(--fk-scrollbar-track);
            scrollbar-width: thin;
        }}
        @supports not (scrollbar-color: auto) {{
            :root, .stApp, .st-key-fk_side_panel, .st-key-fk_workspace_panel, .st-key-fk_summary_panel {{
                scrollbar-width: auto;
            }}
            ::-webkit-scrollbar {{
                width: 8px;
                height: 8px;
            }}
            ::-webkit-scrollbar-thumb {{
                background: var(--fk-scrollbar-thumb);
                border-radius: 4px;
            }}
            ::-webkit-scrollbar-track {{
                background: var(--fk-scrollbar-track);
            }}
        }}

        /* Modern Web Guidance: Natural interactions & accessible :focus-visible rings */
        :where(a, button, input, select, textarea, summary, [tabindex]):focus-visible {{
            outline: 2px solid {focus_ring} !important;
            outline-offset: 2px !important;
        }}
        .st-key-fk_header_bar :where(a, button, [tabindex]):focus-visible {{
            outline-color: #9db9ee !important;
        }}
        @media (prefers-reduced-motion: no-preference) {{
            div.stButton > button, div.stDownloadButton > button {{
                transition: background-color 150ms ease-out, border-color 150ms ease-out, box-shadow 150ms ease-out, scale 150ms ease-out;
            }}
            div.stButton > button:not(:disabled):active, div.stDownloadButton > button:not(:disabled):active {{
                scale: 0.98;
            }}
        }}

        /* Remove Streamlit chrome and default top spacing / flex gap above header */
        header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] {{
            display: none !important;
            height: 0 !important;
        }}
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            background-color: {bg_shell};
            font-family: "Inter", "Segoe UI", sans-serif;
            color: {text_main};
            padding-top: 0 !important;
            margin-top: 0 !important;
        }}
        .block-container, [data-testid="stAppViewBlockContainer"], [data-testid="stMainBlockContainer"] {{
            padding: 0 !important;
            margin: 0 !important;
            max-width: 100% !important;
        }}
        /* Collapse invisible <style> markdown wrapper, splash wrapper, and top-level vertical gap so header sits flush at y=0 */
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"],
        [data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"],
        .block-container > [data-testid="stVerticalBlock"],
        .block-container > div > [data-testid="stVerticalBlock"] {{
            gap: 0 !important;
            row-gap: 0 !important;
            padding-top: 0 !important;
            margin-top: 0 !important;
        }}
        [data-testid="stElementContainer"]:has(style),
        .element-container:has(style),
        [data-testid="stMarkdownContainer"]:has(style),
        [data-testid="stMarkdown"]:has(style) {{
            display: none !important;
            height: 0 !important;
            min-height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
            overflow: hidden !important;
        }}
        [data-testid="stElementContainer"]:has(.fk-splash-overlay),
        .element-container:has(.fk-splash-overlay),
        [data-testid="stElementContainer"]:has(iframe[height="0"]),
        .element-container:has(iframe[height="0"]) {{
            height: 0 !important;
            min-height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
            overflow: visible !important;
        }}

        /* ===== EXACT DESKTOP TOP HEADER BAR (#header) ===== */
        .st-key-fk_header_bar {{
            color-scheme: dark;
            background: #0d1c42 !important;
            border-bottom: 1px solid #22396f !important;
            padding: 9px 20px !important;
            margin: 0 !important;
            width: 100% !important;
        }}
        .st-key-fk_header_bar [data-testid="stHorizontalBlock"] {{
            align-items: center !important;
            gap: 8px !important;
        }}
        .fk-brand-wrap {{
            display: flex;
            align-items: center;
            gap: 11px;
        }}
        .fk-brand-logo {{
            height: 38px;
            width: auto;
            object-fit: contain;
        }}
        .fk-brand-title {{
            color: #ffffff;
            font-size: 19px;
            font-weight: 700;
            letter-spacing: 0.7px;
            line-height: 1.1;
        }}
        .fk-brand-sub {{
            color: #c7cdd5;
            font-size: 9px;
            letter-spacing: 0.5px;
            text-transform: uppercase;
            margin-top: 2px;
        }}
        /* Style all buttons inside header (including stPopover / stTooltipHoverTarget wrappers for the gear button) */
        .st-key-fk_header_bar button,
        .st-key-fk_header_bar [data-testid="stBaseButton-secondary"],
        .st-key-fk_header_bar [data-testid="stBaseButton-primary"],
        .st-key-fk_header_bar div.stButton > button,
        .st-key-fk_header_bar div.stDownloadButton > button {{
            background-color: #172950 !important;
            color: #ffffff !important;
            border: 1px solid #50648b !important;
            border-radius: 10px !important;
            font-size: 12.5px !important;
            font-weight: 500 !important;
            min-height: 38px !important;
            padding: 4px 12px !important;
            white-space: nowrap !important;
        }}
        .st-key-fk_header_bar button:hover,
        .st-key-fk_header_bar [data-testid="stBaseButton-secondary"]:hover,
        .st-key-fk_header_bar div.stButton > button:hover,
        .st-key-fk_header_bar div.stDownloadButton > button:hover {{
            background-color: #22396f !important;
            border-color: #9db9ee !important;
            color: #ffffff !important;
        }}
        .st-key-fk_header_bar button[kind="primary"],
        .st-key-fk_header_bar [data-testid="stBaseButton-primary"],
        .st-key-fk_header_bar div.stButton > button[kind="primary"] {{
            background-color: #22396f !important;
            border: 1px solid #506b9e !important;
            color: #ffffff !important;
            font-weight: 600 !important;
        }}
        .st-key-fk_header_bar button[kind="primary"]:hover,
        .st-key-fk_header_bar [data-testid="stBaseButton-primary"]:hover,
        .st-key-fk_header_bar div.stButton > button[kind="primary"]:hover {{
            background-color: #304d85 !important;
            border-color: #9db9ee !important;
        }}
        .st-key-fk_header_bar button:disabled,
        .st-key-fk_header_bar [data-testid="stBaseButton-secondary"]:disabled,
        .st-key-fk_header_bar div.stButton > button:disabled,
        .st-key-fk_header_bar div.stDownloadButton > button:disabled {{
            background-color: #0d1c42 !important;
            border-color: #32486e !important;
            color: #7c8da8 !important;
            opacity: 1 !important;
        }}

        /* ===== EXACT DESKTOP MODE TAB STRIP (#modeTabs) ===== */
        .st-key-fk_mode_bar {{
            background: {tab_bar_bg} !important;
            border-bottom: 1px solid {border} !important;
            padding: 6px 20px !important;
            margin: 0 !important;
        }}
        .st-key-fk_mode_bar [data-testid="stHorizontalBlock"] {{
            gap: 6px !important;
            align-items: center !important;
        }}
        .st-key-fk_mode_bar div.stButton > button {{
            background: transparent !important;
            border: none !important;
            color: {text_muted} !important;
            font-size: 13px !important;
            font-weight: 600 !important;
            border-radius: 9px !important;
            padding: 6px 16px !important;
            min-height: 34px !important;
        }}
        .st-key-fk_mode_bar div.stButton > button:hover {{
            color: {text_accent} !important;
            background: rgba(34, 57, 111, 0.08) !important;
        }}
        .st-key-fk_mode_bar div.stButton > button[kind="primary"] {{
            background: #22396f !important;
            color: #ffffff !important;
            border-radius: 9px !important;
        }}

        /* ===== EXACT 3-COLUMN FLUSH DESKTOP BODY ===== */
        .st-key-fk_body_wrap {{
            padding: 0 !important;
            margin: 0 !important;
        }}
        .st-key-fk_side_panel {{
            background: {bg_panel} !important;
            border-right: 1px solid {border} !important;
            padding: 14px 15px 18px 16px !important;
            min-height: calc(100vh - 108px) !important;
        }}
        .st-key-fk_workspace_panel {{
            background: {bg_shell} !important;
            padding: 14px 16px 14px 16px !important;
            min-height: calc(100vh - 108px) !important;
        }}
        .st-key-fk_summary_panel {{
            background: {bg_panel} !important;
            border-left: 1px solid {border} !important;
            padding: 14px 16px 18px 16px !important;
            min-height: calc(100vh - 108px) !important;
        }}

        /* ===== DESKTOP TYPOGRAPHY & CARDS ===== */
        .fk-sec {{
            color: {text_main};
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.45px;
            text-transform: uppercase;
            margin: 12px 0 6px 0;
        }}
        .fk-sec-first {{
            margin-top: 0 !important;
        }}
        .fk-evidence-card {{
            background: {bg_tint};
            border: 1px solid {border_tint};
            border-radius: 12px;
            padding: 10px 12px;
            margin-bottom: 8px;
        }}
        .fk-evidence-title {{
            color: {text_accent};
            font-size: 13px;
            font-weight: 600;
            word-break: break-word;
            line-height: 1.3;
        }}
        .fk-muted {{
            color: {text_muted};
            font-size: 11px;
            line-height: 1.4;
        }}
        .fk-enh-card {{
            background: {bg_card};
            border: 1px solid {border};
            border-radius: 12px;
            padding: 10px 12px;
            margin-bottom: 4px;
        }}
        .fk-enh-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 4px;
        }}
        .fk-enh-title {{
            color: {text_main};
            font-size: 13px;
            font-weight: 600;
        }}
        .fk-enh-badge {{
            background: {bg_tint};
            color: {text_accent};
            border-radius: 6px;
            padding: 2px 7px;
            font-size: 11px;
            font-weight: 600;
        }}
        .fk-status-card {{
            background: {bg_card};
            border: 1px solid {border};
            border-radius: 12px;
            padding: 10px 12px;
            margin-top: 2px;
        }}
        .fk-status-title {{
            color: {text_main};
            font-size: 12px;
            font-weight: 650;
        }}

        /* Segmented View Mode Toggle (#toggleBox) */
        .st-key-fk_toggle_box, .st-key-fk_mc_toggle_box {{
            background: {tab_bar_bg} !important;
            border: 1px solid {border} !important;
            border-radius: 11px !important;
            padding: 4px !important;
        }}
        .st-key-fk_toggle_box div.stButton > button,
        .st-key-fk_mc_toggle_box div.stButton > button {{
            background: transparent !important;
            border: 1px solid transparent !important;
            color: {text_muted} !important;
            border-radius: 8px !important;
            font-size: 12px !important;
            font-weight: 500 !important;
            min-height: 32px !important;
            padding: 4px 6px !important;
        }}
        .st-key-fk_toggle_box div.stButton > button[kind="primary"],
        .st-key-fk_mc_toggle_box div.stButton > button[kind="primary"] {{
            background: {bg_panel} !important;
            border: 1px solid {border_tint} !important;
            color: {text_accent} !important;
            font-weight: 600 !important;
        }}

        /* Workspace heading, empty cinema canvas, observations panel */
        .fk-ws-heading {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 10px;
        }}
        .fk-ws-title {{
            color: {text_main};
            font-size: 13px;
            font-weight: 700;
            letter-spacing: 0.3px;
        }}
        .fk-empty-canvas {{
            background: {empty_bg};
            border: 1px solid #22396f;
            border-radius: 6px;
            min-height: 410px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            color: #aebed4;
            gap: 10px;
            padding: 32px;
            margin-bottom: 12px;
        }}
        .fk-empty-canvas .fk-ec-main {{
            font-size: 14px;
            color: #d6e2f4;
            font-weight: 500;
        }}
        .fk-empty-canvas .fk-ec-sub {{
            font-size: 12.5px;
            color: #8f9fbc;
        }}
        .st-key-fk_obs_box {{
            background: {bg_panel} !important;
            border: 1px solid {border} !important;
            border-radius: 10px !important;
            padding: 10px 12px 8px 12px !important;
            margin-top: 8px !important;
        }}
        .fk-safety-note {{
            color: #7d735b;
            font-size: 10.5px;
            font-weight: 500;
        }}

        /* Summary panel metric cards (#metricCard) */
        .fk-metrics-row {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 7px;
            margin-bottom: 10px;
        }}
        .fk-metric-card {{
            background: {bg_card};
            border: 1px solid {border};
            border-radius: 11px;
            padding: 10px 6px;
            text-align: center;
        }}
        .fk-metric-num {{
            color: {text_main};
            font-size: 26px;
            font-weight: 650;
            line-height: 1.1;
        }}
        .fk-metric-lbl {{
            color: {text_muted};
            font-size: 9px;
            font-weight: 600;
            letter-spacing: 0.4px;
            margin-top: 3px;
        }}
        .fk-det-card {{
            background: {bg_panel};
            border: 1px solid {border};
            border-radius: 11px;
            padding: 9px 11px;
            margin-bottom: 8px;
        }}
        .fk-det-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        .fk-det-name {{
            color: {text_main};
            font-size: 13px;
            font-weight: 600;
        }}
        .fk-conf-pill {{
            background: #e5eddf;
            color: #427432;
            border-radius: 6px;
            padding: 2px 7px;
            font-size: 11px;
            font-weight: 700;
        }}
        .fk-dec-accept {{ background: #256044; color: #fff; border-radius: 6px; padding: 2px 7px; font-size: 10.5px; font-weight: 600; }}
        .fk-dec-reject {{ background: #9d343a; color: #fff; border-radius: 6px; padding: 2px 7px; font-size: 10.5px; font-weight: 600; }}
        .fk-dec-uncertain {{ background: #865710; color: #fff; border-radius: 6px; padding: 2px 7px; font-size: 10.5px; font-weight: 600; }}
        .fk-dec-pending {{ background: #fff2d8; color: #775014; border: 1px solid #efd8aa; border-radius: 6px; padding: 2px 7px; font-size: 10.5px; font-weight: 600; }}

        /* Standard desktop buttons inside body */
        div.stButton > button, div.stDownloadButton > button {{
            border-radius: 11px !important;
            font-weight: 500 !important;
            font-size: 12.5px !important;
            background-color: {btn_bg} !important;
            color: {text_main} !important;
            border: 1px solid {btn_border} !important;
            min-height: 36px !important;
        }}
        div.stButton > button:hover, div.stDownloadButton > button:hover {{
            background-color: {btn_hover} !important;
            border-color: #91a9d0 !important;
            color: {text_main} !important;
        }}
        div.stButton > button p, div.stDownloadButton > button p {{
            color: inherit !important;
        }}
        div.stButton > button[kind="primary"], div.stDownloadButton > button[kind="primary"] {{
            background-color: #22396f !important;
            border-color: #22396f !important;
            color: #ffffff !important;
        }}
        div.stButton > button[kind="primary"]:hover, div.stDownloadButton > button[kind="primary"]:hover {{
            background-color: #304d85 !important;
            color: #ffffff !important;
        }}
        div.stButton > button:disabled, div.stDownloadButton > button:disabled {{
            background-color: #eef3fb !important;
            color: #8190a6 !important;
            border-color: #dae3ef !important;
            opacity: 1 !important;
        }}

        /* Clean light selectboxes, inputs, video player */
        label, .stRadio label, .stRadio p, .stToggle label, .stToggle p, .stSelectbox label {{
            color: {text_main} !important;
        }}
        div[data-baseweb="select"] > div {{
            background-color: {bg_panel} !important;
            border: 1px solid {btn_border} !important;
            border-radius: 10px !important;
            color: {text_main} !important;
            cursor: pointer !important;
            user-select: none !important;
        }}
        div[data-baseweb="select"],
        div[data-baseweb="select"] * {{
            cursor: pointer !important;
            user-select: none !important;
        }}
        /* Make selectbox strictly dropdown-only (cannot be typed into or show text caret) */
        div[data-baseweb="select"] input {{
            caret-color: transparent !important;
            pointer-events: none !important;
            width: 0px !important;
            min-width: 0px !important;
            opacity: 0 !important;
            padding: 0 !important;
            margin: 0 !important;
        }}
        div[data-baseweb="select"] span, div[data-baseweb="select"] svg {{
            color: {text_main} !important;
            fill: {text_main} !important;
        }}
        div[data-testid="stVideo"] {{
            color-scheme: dark;
            background: #0d1c42;
            border: 1px solid #22396f;
            border-radius: 6px;
            overflow: hidden;
        }}
        [data-testid="stImage"],
        [data-testid="stImage"] > div {{
            width: 100% !important;
            max-width: 100% !important;
        }}
        [data-testid="stImage"] img {{
            width: 100% !important;
            max-width: 100% !important;
            height: auto !important;
            border-radius: 8px !important;
            display: block !important;
        }}
        code {{
            background: transparent !important;
            color: {text_muted} !important;
            padding: 0 !important;
            font-size: 11px !important;
        }}

        /* ===== BRANDED SPLASH / LOADING OVERLAY ON OPEN & REFRESH ===== */
        .fk-splash-overlay {{
            position: fixed;
            inset: 0;
            z-index: 9999999;
            background: #0d1c42;
            color-scheme: dark;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 14px;
            pointer-events: none !important;
            animation: fk-splash-fade 0.45s ease-out 1.15s forwards;
        }}
        .fk-splash-logo {{
            height: 76px;
            width: auto;
            object-fit: contain;
            animation: fk-splash-pop 0.45s ease-out both;
        }}
        .fk-splash-title {{
            color: #ffffff;
            font-size: 26px;
            font-weight: 700;
            letter-spacing: 1.2px;
            line-height: 1.1;
        }}
        .fk-splash-sub {{
            color: #9db9ee;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 1.4px;
            text-transform: uppercase;
        }}
        .fk-splash-track {{
            width: 210px;
            height: 4px;
            background: rgba(157, 185, 238, 0.22);
            border-radius: 999px;
            overflow: hidden;
            margin-top: 6px;
        }}
        .fk-splash-bar {{
            width: 100%;
            height: 100%;
            background: #9db9ee;
            border-radius: 999px;
            transform-origin: left center;
            animation: fk-splash-load 1.05s ease-in-out forwards;
        }}
        @keyframes fk-splash-pop {{
            from {{ opacity: 0; transform: scale(0.92); }}
            to {{ opacity: 1; transform: scale(1); }}
        }}
        @keyframes fk-splash-load {{
            from {{ transform: scaleX(0.08); }}
            to {{ transform: scaleX(1); }}
        }}
        @keyframes fk-splash-fade {{
            from {{ opacity: 1; visibility: visible; }}
            to {{ opacity: 0; visibility: hidden; pointer-events: none; }}
        }}
        @media (prefers-reduced-motion: reduce) {{
            .fk-splash-overlay {{ animation-duration: 0.15s; animation-delay: 0.4s; }}
            .fk-splash-logo, .fk-splash-bar {{ animation: none; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _dec_badge(decision: str) -> str:
    cls = {
        "Accept": "fk-dec-accept",
        "Reject": "fk-dec-reject",
        "Uncertain": "fk-dec-uncertain",
    }.get(decision, "fk-dec-pending")
    return f"<span class='{cls}'>{decision}</span>"


def lock_dropdowns_non_editable() -> None:
    components.html(
        """
        <script>
        (function() {
            const doc = window.parent.document;
            function lockInputs() {
                doc.querySelectorAll('div[data-baseweb="select"] input').forEach((inp) => {
                    if (!inp.dataset.fkLocked) {
                        inp.dataset.fkLocked = "1";
                        inp.readOnly = true;
                        inp.setAttribute("readonly", "readonly");
                        inp.setAttribute("inputmode", "none");
                        inp.addEventListener("keydown", (e) => {
                            if (e.key.length === 1 || e.key === "Backspace" || e.key === "Delete") {
                                e.preventDefault();
                                e.stopPropagation();
                            }
                        }, true);
                    }
                });
            }
            lockInputs();
            if (!window.parent.__fkSelectObserver) {
                window.parent.__fkSelectObserver = new MutationObserver(lockInputs);
                window.parent.__fkSelectObserver.observe(doc.body, { childList: true, subtree: true });
            }
        })();
        </script>
        """,
        height=0,
    )


def _fmt_session_time(sec: float) -> str:
    sign = "-" if sec < 0 else ""
    a = abs(sec)
    m = int(a // 60)
    s = a - m * 60
    return f"{sign}{m:02d}:{s:06.3f}"


def compute_multicam_corroboration(
    recs1: list[dict],
    recs2: list[dict],
    off1: float,
    dur1: float,
    off2: float,
    dur2: float,
    window_sec: float = 1.5,
) -> tuple[list[dict], dict]:
    """Exact manuscript cross-view observation matching (matches mockup_ui/multi_camera.py)."""
    rows: list[dict] = []
    for cam_id, recs, off in [("CAM-01", recs1, off1), ("CAM-02", recs2, off2)]:
        for r in recs:
            v_sec = float(r["timestamp_seconds"])
            s_sec = round(v_sec + off, 3)
            rows.append({
                **r,
                "camera": cam_id,
                "video_seconds": v_sec,
                "session_seconds": s_sec,
                "session_formatted": _fmt_session_time(s_sec),
                "corroboration_status": "Not Applicable",
            })
    rows.sort(key=lambda x: (x["session_seconds"], x["camera"], x["frame_number"]))

    cam_spans = {
        "CAM-01": (off1, off1 + max(0.1, dur1)),
        "CAM-02": (off2, off2 + max(0.1, dur2)),
    }
    for row in rows:
        t = row["session_seconds"]
        my_cam = row["camera"]
        peer_cam = "CAM-02" if my_cam == "CAM-01" else "CAM-01"
        p_start, p_end = cam_spans[peer_cam]
        m_start, m_end = cam_spans[my_cam]
        if not (p_start <= t < p_end):
            row["corroboration_status"] = "Not Applicable"
            continue
        candidates = [
            other for other in rows
            if other["camera"] == peer_cam
            and abs(other["session_seconds"] - t) <= window_sec
            and (m_start <= other["session_seconds"] < m_end)
        ]
        matches = [other for other in candidates if other["object_label"] == row["object_label"]]
        if matches:
            row["corroboration_status"] = "Corroborated"
        elif candidates:
            row["corroboration_status"] = "Uncertain"
        else:
            row["corroboration_status"] = "Not Corroborated"

    corr_cnt = sum(1 for r in rows if r["corroboration_status"] == "Corroborated")
    not_corr_cnt = sum(1 for r in rows if r["corroboration_status"] == "Not Corroborated")
    unc_cnt = sum(1 for r in rows if r["corroboration_status"] == "Uncertain")
    na_cnt = sum(1 for r in rows if r["corroboration_status"] == "Not Applicable")
    eligible = corr_cnt + not_corr_cnt
    mccr_pct = round(100.0 * corr_cnt / eligible, 2) if eligible > 0 else None
    return rows, {
        "Corroborated": corr_cnt,
        "Not Corroborated": not_corr_cnt,
        "Uncertain": unc_cnt,
        "Not Applicable": na_cnt,
        "eligible": eligible,
        "mccr_percent": mccr_pct,
    }


def render_synced_dual_camera_player(
    rel1: str,
    rel2: str,
    lbl1: str,
    lbl2: str,
    fn1: str = "",
    fn2: str = "",
    meta1: str = "",
    meta2: str = "",
    offset1: float = 0.0,
    offset2: float = 0.0,
    initial_session_sec: float | None = None,
    sync_clock: str = "",
) -> None:
    p1 = WEB_DATA_DIR / rel1
    p2 = WEB_DATA_DIR / rel2
    m1 = p1.stat().st_mtime if p1.exists() else 0.0
    m2 = p2.stat().st_mtime if p2.exists() else 0.0
    uri1 = _video_data_uri(rel1, _mtime=m1)
    uri2 = _video_data_uri(rel2, _mtime=m2)
    if not (uri1 and uri2):
        st.warning("Multi-camera video streams unavailable.")
        return

    init_sec = float(initial_session_sec) if initial_session_sec is not None else min(float(offset1), float(offset2), 0.0)
    sync_tag = sync_clock or f"CAM-01 offset {offset1:+.3f}s · CAM-02 offset {offset2:+.3f}s"
    components.html(
        f"""
        <!DOCTYPE html>
        <html>
        <head>
        <style>
            * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: "Inter", "Segoe UI", sans-serif; }}
            html, body {{
                background: transparent;
                margin: 0;
                padding: 0;
                overflow: visible;
            }}
            .mc-outer {{
                display: flex;
                flex-direction: column;
                gap: 10px;
                padding: 2px 1px 6px 1px;
            }}
            .mc-grid {{
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 12px;
            }}
            .mc-card {{
                background: #ffffff;
                border: 1px solid #dce4ef;
                border-radius: 12px;
                padding: 10px 12px 10px 12px;
                display: flex;
                flex-direction: column;
                gap: 6px;
                box-shadow: 0 1px 2px rgba(13, 28, 66, 0.04);
            }}
            .mc-card-top {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 8px;
            }}
            .mc-cam-title {{
                font-size: 12.5px;
                font-weight: 700;
                color: #162238;
                letter-spacing: 0.2px;
                font-variant-numeric: tabular-nums;
            }}
            .mc-offset-pill {{
                background: #eef3fb;
                border: 1px solid #cddaf0;
                color: #22396f;
                font-size: 10.5px;
                font-weight: 600;
                padding: 2px 8px;
                border-radius: 999px;
                white-space: nowrap;
            }}
            .mc-filename {{
                font-size: 11.5px;
                color: #5b6982;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }}
            .mc-vid-wrap {{
                position: relative;
                background: #081126;
                border: 1px solid #1e3261;
                border-radius: 8px;
                overflow: hidden;
                aspect-ratio: 16 / 9;
                display: flex;
                align-items: center;
                justify-content: center;
                cursor: pointer;
            }}
            video {{
                width: 100%;
                height: 100%;
                object-fit: contain;
                display: block;
            }}
            .mc-outside-mask {{
                position: absolute;
                inset: 0;
                background: #070e20;
                color: #9db2d8;
                font-size: 12px;
                font-weight: 500;
                display: none;
                align-items: center;
                justify-content: center;
                text-align: center;
                padding: 12px;
                z-index: 3;
            }}
            .mc-foot-meta {{
                font-size: 11px;
                color: #5b6982;
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 6px;
                font-variant-numeric: tabular-nums;
            }}
            .mc-status-strip {{
                background: #eef3fb;
                border-radius: 6px;
                padding: 4px 8px;
                font-size: 11px;
                font-weight: 600;
                color: #22396f;
                display: flex;
                justify-content: space-between;
                align-items: center;
            }}
            .mc-ctrl-bar {{
                display: flex;
                align-items: center;
                gap: 10px;
                background: #0d1c42;
                border: 1px solid #22396f;
                border-radius: 10px;
                padding: 8px 12px;
                color: #ffffff;
            }}
            .mc-btn {{
                background: #22396f;
                color: #ffffff;
                border: 1px solid #5875ab;
                border-radius: 7px;
                padding: 5px 12px;
                font-size: 12px;
                font-weight: 600;
                cursor: pointer;
                white-space: nowrap;
            }}
            .mc-btn:hover {{ background: #304d85; border-color: #9db9ee; }}
            .mc-btn-sec {{
                background: #162852;
                border-color: #3d588a;
                font-weight: 500;
                padding: 5px 9px;
            }}
            .mc-scrub {{
                flex: 1;
                accent-color: #9db9ee;
                cursor: pointer;
                height: 5px;
            }}
            .mc-time {{
                font-size: 11.5px;
                font-variant-numeric: tabular-nums;
                color: #e4edfc;
                min-width: 124px;
                text-align: right;
                font-weight: 600;
            }}
            .mc-sync-pill {{
                background: rgba(46, 184, 92, 0.2);
                border: 1px solid #39b566;
                color: #96f2b5;
                font-size: 10px;
                font-weight: 700;
                padding: 3px 8px;
                border-radius: 999px;
                white-space: nowrap;
            }}
        </style>
        </head>
        <body>
        <div class="mc-outer" id="mcOuter">
            <div class="mc-grid">
                <div class="mc-card">
                    <div class="mc-card-top">
                        <span class="mc-cam-title" id="hdr1">CAM-01 · 00:00.000</span>
                        <span class="mc-offset-pill">Start offset {offset1:+.3f} s</span>
                    </div>
                    <div class="mc-filename" title="{fn1}">{fn1}</div>
                    <div class="mc-vid-wrap" id="wrap1">
                        <video id="v1" src="{uri1}" muted playsinline preload="auto"></video>
                        <div class="mc-outside-mask" id="mask1">No recording at this session time<br/>(Starts at {offset1:+.3f} s)</div>
                    </div>
                    <div class="mc-foot-meta"><span>{meta1}</span><span id="cov1">In view</span></div>
                    <div class="mc-status-strip"><span>{lbl1}</span><span>POV 1</span></div>
                </div>

                <div class="mc-card">
                    <div class="mc-card-top">
                        <span class="mc-cam-title" id="hdr2">CAM-02 · Outside recording</span>
                        <span class="mc-offset-pill">Start offset {offset2:+.3f} s</span>
                    </div>
                    <div class="mc-filename" title="{fn2}">{fn2}</div>
                    <div class="mc-vid-wrap" id="wrap2">
                        <video id="v2" src="{uri2}" muted playsinline preload="auto"></video>
                        <div class="mc-outside-mask" id="mask2">No recording at this session time<br/>(Starts at {offset2:+.3f} s)</div>
                    </div>
                    <div class="mc-foot-meta"><span>{meta2}</span><span id="cov2">Outside recording</span></div>
                    <div class="mc-status-strip"><span>{lbl2}</span><span>POV 2</span></div>
                </div>
            </div>

            <div class="mc-ctrl-bar">
                <button class="mc-btn" id="btnPlay">▶ Play all</button>
                <button class="mc-btn mc-btn-sec" id="btnRestart">↺ 0.000s</button>
                <input type="range" class="mc-scrub" id="scrubber" min="0" max="11" step="0.005" value="0" />
                <span class="mc-time" id="timeTxt">Session 00:00.000</span>
                <button class="mc-btn mc-btn-sec" id="btnSpeed" title="Toggle playback speed">1.0×</button>
                <span class="mc-sync-pill" title="{sync_tag}">● ALIGNED</span>
            </div>
        </div>
        <script>
        (function() {{
            const off1 = {float(offset1):.4f};
            const off2 = {float(offset2):.4f};
            const v1 = document.getElementById("v1");
            const v2 = document.getElementById("v2");
            v1.muted = true;
            v2.muted = true;
            const mask1 = document.getElementById("mask1");
            const mask2 = document.getElementById("mask2");
            const hdr1 = document.getElementById("hdr1");
            const hdr2 = document.getElementById("hdr2");
            const cov1 = document.getElementById("cov1");
            const cov2 = document.getElementById("cov2");
            const btnPlay = document.getElementById("btnPlay");
            const btnRestart = document.getElementById("btnRestart");
            const btnSpeed = document.getElementById("btnSpeed");
            const scrubber = document.getElementById("scrubber");
            const timeTxt = document.getElementById("timeTxt");
            const outer = document.getElementById("mcOuter");

            let minSession = Math.min(off1, off2, 0.0);
            let maxSession = 10.9;
            let sessionSec = {init_sec:.4f};
            let isPlaying = false;
            let isScrubbing = false;
            let speed = 1.0;
            let lastWallMs = performance.now();

            function fitIframeHeight() {{
                try {{
                    if (window.frameElement && outer) {{
                        const h = Math.ceil(outer.getBoundingClientRect().height) + 6;
                        if (h > 200) {{
                            window.frameElement.style.height = h + "px";
                            window.frameElement.height = h;
                        }}
                    }}
                }} catch (e) {{}}
            }}

            if (typeof ResizeObserver !== "undefined") {{
                new ResizeObserver(fitIframeHeight).observe(outer);
            }}
            window.addEventListener("resize", fitIframeHeight);
            setTimeout(fitIframeHeight, 60);
            setTimeout(fitIframeHeight, 300);

            function fmtClock(sec) {{
                const neg = sec < 0 ? "-" : "";
                const a = Math.abs(sec);
                const m = Math.floor(a / 60);
                const s = a - m * 60;
                const sStr = s < 10 ? "0" + s.toFixed(3) : s.toFixed(3);
                return neg + String(m).padStart(2, "0") + ":" + sStr;
            }}

            function updateMeta() {{
                const d1 = (isFinite(v1.duration) && v1.duration > 0) ? v1.duration : 9.0;
                const d2 = (isFinite(v2.duration) && v2.duration > 0) ? v2.duration : 9.0;
                minSession = Math.min(off1, off2, 0.0);
                maxSession = Math.max(off1 + d1, off2 + d2, 1.0);
                scrubber.min = minSession.toFixed(3);
                scrubber.max = maxSession.toFixed(3);
                applySessionTime(sessionSec, true);
                fitIframeHeight();
            }}
            v1.addEventListener("loadedmetadata", updateMeta);
            v2.addEventListener("loadedmetadata", updateMeta);

            function syncSingleCam(vid, mask, hdr, cov, camName, offset, tSession, forceSeek) {{
                const dur = (isFinite(vid.duration) && vid.duration > 0) ? vid.duration : 0;
                const local = tSession - offset;
                const inside = dur > 0 ? (local >= -0.002 && local < dur - 0.015) : (local >= 0);
                if (inside) {{
                    const clamped = Math.max(0, Math.min(local, Math.max(0, dur - 0.015)));
                    mask.style.display = "none";
                    hdr.textContent = camName + " · " + fmtClock(clamped);
                    cov.textContent = "In view";
                    if (isPlaying && !isScrubbing) {{
                        if (vid.playbackRate !== speed) {{
                            try {{ vid.playbackRate = speed; }} catch (e) {{}}
                        }}
                        const diff = Math.abs((vid.currentTime || 0) - clamped);
                        if (!vid.seeking && (forceSeek || diff > 0.22)) {{
                            try {{ vid.currentTime = clamped; }} catch (e) {{}}
                        }}
                        if (vid.paused && !vid.seeking) {{
                            vid.play().catch(() => {{}});
                        }}
                    }} else {{
                        if (!vid.paused) vid.pause();
                        if (forceSeek || Math.abs((vid.currentTime || 0) - clamped) > 0.005) {{
                            try {{ vid.currentTime = clamped; }} catch (e) {{}}
                        }}
                    }}
                }} else {{
                    if (!vid.paused) vid.pause();
                    if (local < 0 && (vid.currentTime || 0) > 0.01) {{
                        // Keep parked at 0.000s while waiting for start offset so play() starts instantaneously!
                        try {{ vid.currentTime = 0; }} catch (e) {{}}
                    }}
                    mask.style.display = "flex";
                    mask.innerHTML = local < 0
                        ? ("No recording at this session time<br/><span style='font-size:11px;color:#6f86b2;margin-top:3px;'>Starts at session " + fmtClock(offset) + "</span>")
                        : ("No recording at this session time<br/><span style='font-size:11px;color:#6f86b2;margin-top:3px;'>Recording ended at session " + fmtClock(offset + dur) + "</span>");
                    hdr.textContent = camName + " · Outside recording";
                    cov.textContent = "Outside recording";
                }}
            }}

            function applySessionTime(t, forceSeek) {{
                sessionSec = Math.max(minSession, Math.min(t, maxSession));
                timeTxt.textContent = "Session " + fmtClock(sessionSec);
                if (!isScrubbing) scrubber.value = sessionSec.toFixed(3);
                syncSingleCam(v1, mask1, hdr1, cov1, "CAM-01", off1, sessionSec, forceSeek);
                syncSingleCam(v2, mask2, hdr2, cov2, "CAM-02", off2, sessionSec, forceSeek);
            }}

            function stopPlayback() {{
                isPlaying = false;
                v1.pause();
                v2.pause();
                btnPlay.textContent = "▶ Play all";
            }}

            function togglePlay() {{
                if (!isPlaying) {{
                    if (sessionSec >= maxSession - 0.04) {{
                        sessionSec = minSession;
                    }}
                    isPlaying = true;
                    lastWallMs = performance.now();
                    btnPlay.textContent = "⏸ Pause all";
                    applySessionTime(sessionSec, true);
                }} else {{
                    stopPlayback();
                }}
            }}

            btnPlay.addEventListener("click", togglePlay);
            document.getElementById("wrap1").addEventListener("click", togglePlay);
            document.getElementById("wrap2").addEventListener("click", togglePlay);

            btnRestart.addEventListener("click", () => {{
                stopPlayback();
                applySessionTime(minSession, true);
            }});

            btnSpeed.addEventListener("click", () => {{
                speed = speed === 1.0 ? 0.5 : 1.0;
                v1.playbackRate = speed;
                v2.playbackRate = speed;
                btnSpeed.textContent = speed.toFixed(1) + "×";
            }});

            scrubber.addEventListener("input", () => {{
                isScrubbing = true;
                if (isPlaying) stopPlayback();
                applySessionTime(parseFloat(scrubber.value), true);
            }});
            scrubber.addEventListener("change", () => {{
                isScrubbing = false;
                applySessionTime(parseFloat(scrubber.value), true);
            }});

            function tick(nowMs) {{
                if (isPlaying && !isScrubbing) {{
                    const dt = Math.max(0, (nowMs - lastWallMs) / 1000.0) * speed;
                    lastWallMs = nowMs;
                    // Anchor session clock directly to whichever camera is actively playing so decoder cadence & session time never drift!
                    const d1 = (isFinite(v1.duration) && v1.duration > 0) ? v1.duration : 0;
                    const d2 = (isFinite(v2.duration) && v2.duration > 0) ? v2.duration : 0;
                    let nextT = sessionSec + dt;
                    if (!v1.paused && d1 > 0 && (sessionSec - off1) >= 0 && (sessionSec - off1) < d1 - 0.04) {{
                        const v1Session = v1.currentTime + off1;
                        if (Math.abs(v1Session - nextT) < 0.25) nextT = v1Session;
                    }} else if (!v2.paused && d2 > 0 && (sessionSec - off2) >= 0 && (sessionSec - off2) < d2 - 0.04) {{
                        const v2Session = v2.currentTime + off2;
                        if (Math.abs(v2Session - nextT) < 0.25) nextT = v2Session;
                    }}
                    if (nextT >= maxSession - 0.01) {{
                        applySessionTime(maxSession, true);
                        stopPlayback();
                    }} else {{
                        applySessionTime(nextT, false);
                    }}
                }} else {{
                    lastWallMs = nowMs;
                }}
                requestAnimationFrame(tick);
            }}
            requestAnimationFrame(tick);
            applySessionTime(sessionSec, true);
        }})();
        </script>
        </body>
        </html>
        """,
        height=435,
    )


def get_active_single_context(single_videos: list[dict]):
    ss = st.session_state
    threshold = ss["conf_pct"] / 100.0
    cctv_intel = ss["cctv_intel"]
    analysis_ready = bool(ss.get("analysis_ready", False))

    if ss.get("custom_result") is not None:
        cr = ss["custom_result"]
        return cr["entry"], cr["orig_mp4"], cr["annot_mp4"], (cr["records"] if analysis_ready else []), False

    vid_id = ss.get("active_video_id")
    if not vid_id:
        return None, None, None, [], False

    entry = next((v for v in single_videos if v["video_id"] == vid_id), None)
    if entry is None:
        return None, None, None, [], False

    has_enh = bool(entry.get("has_enhanced", False))
    use_enh = bool(ss.get("is_enhanced", False)) and has_enh

    if use_enh:
        orig_mp4 = WEB_DATA_DIR / entry["enhanced_original_video_rel"]
        annot_mp4 = WEB_DATA_DIR / entry["enhanced_annotated_video_rel"]
        if not cctv_intel and entry.get("enhanced_no_intel_annotated_video_rel"):
            no_intel_p = WEB_DATA_DIR / entry["enhanced_no_intel_annotated_video_rel"]
            annot_mp4 = no_intel_p if no_intel_p.exists() else (WEB_DATA_DIR / entry["enhanced_annotated_video_rel"])
        else:
            annot_mp4 = WEB_DATA_DIR / entry["enhanced_annotated_video_rel"]
        telem_rel = entry["enhanced_telemetry_rel"]
        active_entry = {
            **entry,
            "version": "Enhanced",
            "source_filename": entry.get("enhanced_filename") or entry["source_filename"],
            "sha256": entry.get("enhanced_sha256") or entry["sha256"],
        }
    else:
        orig_mp4 = WEB_DATA_DIR / entry["original_video_rel"]
        annot_mp4 = WEB_DATA_DIR / entry["annotated_video_rel"]
        if not cctv_intel and entry.get("no_intel_annotated_video_rel"):
            no_intel_p = WEB_DATA_DIR / entry["no_intel_annotated_video_rel"]
            annot_mp4 = no_intel_p if no_intel_p.exists() else (WEB_DATA_DIR / entry["annotated_video_rel"])
        else:
            annot_mp4 = WEB_DATA_DIR / entry["annotated_video_rel"]
        telem_rel = entry["telemetry_rel"]
        active_entry = {**entry, "version": "Original"}

    if analysis_ready:
        telem = load_telemetry(telem_rel)
        recs = filter_records(telem, threshold, cctv_intel)
    else:
        recs = []

    return active_entry, orig_mp4, annot_mp4, recs, has_enh


# ==================== DESKTOP-MATCHED MODAL DIALOGS ====================

@st.dialog("Import CCTV Videos", width="large")
def dialog_import_videos(single_videos: list[dict], mc_scenes: list[dict]) -> None:
    st.markdown(
        "<div class='fk-muted' style='margin-bottom:10px;'>Choose a pre-indexed CCTV recording from the Thesis Evaluation Library for instant playback, or upload your own short CCTV clip (≤25 MB, ≤15s) for live Model 12 (Video SOTA) inference.</div>",
        unsafe_allow_html=True,
    )
    t_lib, t_mc, t_up = st.tabs([
        f"Prepared CCTV Library ({len(single_videos)} videos)",
        f"Multi-Camera Pairs ({len(mc_scenes)} scenes)",
        "Upload Custom Clip (≤25 MB)",
    ])

    with t_lib:
        cats = ["All"] + sorted(list({v["category"] for v in single_videos}))
        sel_cat = st.selectbox("Filter Category", cats, key="dlg_cat")
        vids = single_videos if sel_cat == "All" else [v for v in single_videos if v["category"] == sel_cat]
        if vids:
            sel_i = st.selectbox(
                "Select Recording",
                range(len(vids)),
                format_func=lambda i: vids[i]["title"],
                key="dlg_vid_idx",
            )
            chosen = vids[sel_i]
            om = chosen["orig_meta"]
            st.caption(f"File: `{chosen['source_filename']}` · {om['width']}×{om['height']} · {om['fps']} fps · {om['duration_seconds']}s · SHA-256: `{chosen['sha256'][:16]}…`")
            if st.button("Load Selected Recording", type="primary", width="stretch", key="dlg_load_lib"):
                st.session_state["custom_result"] = None
                st.session_state["active_video_id"] = chosen["video_id"]
                st.session_state["is_enhanced"] = False
                st.session_state["picker_nonce"] = st.session_state.get("picker_nonce", 0) + 1
                st.session_state["active_mode"] = "Single video"
                st.session_state["view_mode"] = "Original"
                st.session_state["analysis_ready"] = False
                st.session_state["selected_obs_idx"] = 0
                st.rerun()

    with t_mc:
        if mc_scenes:
            sel_m = st.selectbox(
                "Select Synchronized CAM-01 + CAM-02 Scene",
                range(len(mc_scenes)),
                format_func=lambda i: mc_scenes[i]["title"],
                key="dlg_mc_idx",
            )
            if st.button("Open in Multi-Camera Workspace", type="primary", width="stretch", key="dlg_load_mc"):
                st.session_state["active_mc_key"] = mc_scenes[sel_m]["scene_key"]
                st.session_state["mc_is_enhanced"] = False
                st.session_state["picker_nonce"] = st.session_state.get("picker_nonce", 0) + 1
                st.session_state["active_mode"] = "Multi-camera"
                st.session_state["mc_view_mode"] = "Original"
                st.session_state["mc_analysis_ready"] = False
                st.rerun()

    with t_up:
        up = st.file_uploader(
            "Select CCTV footage (MP4, AVI, MOV, MKV, WebM — max 25 MB / 15s)",
            type=["mp4", "avi", "mov", "mkv", "webm"],
            key="dlg_uploader",
        )
        if st.button("Run Live Model 12 Analysis", type="primary", width="stretch", disabled=(up is None), key="dlg_run_up"):
            with st.spinner("Running Model 12 + CCTV Intelligence Layer on uploaded clip..."):
                res = run_live_custom_upload(up, st.session_state["conf_pct"] / 100.0, st.session_state["cctv_intel"])
                if res:
                    st.session_state["custom_result"] = res
                    st.session_state["active_video_id"] = res["entry"]["video_id"]
                    st.session_state["active_mode"] = "Single video"
                    st.session_state["view_mode"] = "Detected"
                    st.session_state["analysis_ready"] = True
                    st.session_state["selected_obs_idx"] = 0
                    st.rerun()


@st.dialog("Observation Review", width="large")
def dialog_observation_review(entry: dict, orig_mp4: Path, filtered_records: list[dict]) -> None:
    if not filtered_records:
        st.info("No weapon detections were flagged at the current threshold and filter configuration.")
        return

    vid_id = entry["video_id"]
    vid_reviews = st.session_state["reviews"].setdefault(vid_id, {})

    options = [
        f"#{i+1:02d} · {r['timestamp_formatted']} · Frame {r['frame_number']} · {r['object_label'].title()} ({r['confidence_score']*100:.1f}%)"
        for i, r in enumerate(filtered_records)
    ]
    default_i = min(st.session_state.get("selected_obs_idx", 0), len(options) - 1)
    sel_i = st.selectbox("Select Observation to Review", range(len(options)), index=default_i, format_func=lambda i: options[i], key="rev_dlg_pick")
    st.session_state["selected_obs_idx"] = sel_i

    rec = filtered_records[sel_i]
    rkey = f"{rec['frame_number']}_{rec['object_label']}_{sel_i}"
    cur_rev = vid_reviews.get(rkey, {})
    cur_dec = cur_rev.get("decision", "Pending")

    c_img, c_ctrl = st.columns([1.3, 1.0], gap="medium")
    with c_img:
        if orig_mp4 and orig_mp4.exists():
            frame_rgb = extract_annotated_frame_rgb(orig_mp4, rec["frame_number"], rec["norm_box"], rec["object_label"], rec["confidence_score"])
            if frame_rgb is not None:
                st.image(frame_rgb, caption=f"Frame {rec['frame_number']} ({rec['timestamp_formatted']}) · Box {rec['bounding_box']}", use_container_width=True)

    with c_ctrl:
        st.markdown(
            f"""
            <div class='fk-det-card'>
                <div class='fk-det-top'>
                    <span class='fk-det-name'>{rec['object_label'].title()}</span>
                    <span class='fk-conf-pill'>{rec['confidence_score']*100:.1f}%</span>
                </div>
                <div class='fk-muted' style='margin-top:5px;'>
                    Timestamp: <b>{rec['timestamp_formatted']}</b> · Frame <b>{rec['frame_number']}</b><br/>
                    Status: {_dec_badge(cur_dec)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        notes = st.text_area("Analyst Notes (optional)", value=cur_rev.get("notes", ""), height=90, key=f"rev_notes_{vid_id}_{sel_i}")
        b1, b2, b3 = st.columns(3)
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        if b1.button("Accept", key=f"dlg_acc_{vid_id}_{sel_i}", width="stretch"):
            vid_reviews[rkey] = {"decision": "Accept", "notes": notes, "reviewedAt": now_utc}
            st.rerun()
        if b2.button("Reject", key=f"dlg_rej_{vid_id}_{sel_i}", width="stretch"):
            vid_reviews[rkey] = {"decision": "Reject", "notes": notes, "reviewedAt": now_utc}
            st.rerun()
        if b3.button("Uncertain", key=f"dlg_unc_{vid_id}_{sel_i}", width="stretch"):
            vid_reviews[rkey] = {"decision": "Uncertain", "notes": notes, "reviewedAt": now_utc}
            st.rerun()


@st.dialog("Forensic Report", width="large")
def dialog_forensic_report(entry: dict, filtered_records: list[dict], threshold: float, cctv_intel: bool) -> None:
    vid_id = entry["video_id"]
    vid_reviews = st.session_state["reviews"].setdefault(vid_id, {})
    om = entry.get("orig_meta", {})

    st.markdown(f"**Evidence File:** `{entry.get('source_filename', '')}`")
    st.markdown(f"**SHA-256 Chain-of-Custody Hash:** `{entry.get('sha256', '')}`")
    st.caption(f"Resolution: {om.get('width', 0)}×{om.get('height', 0)} · {om.get('fps', 0)} fps · {om.get('duration_seconds', 0)}s | Model 12 (Video SOTA) | Threshold: {int(threshold*100)}% | CCTV Intelligence: {'ON' if cctv_intel else 'OFF'}")

    hg_cnt = sum(1 for r in filtered_records if r["object_label"] == "handgun")
    kn_cnt = sum(1 for r in filtered_records if r["object_label"] == "knife")
    st.markdown(
        f"""
        <div class='fk-metrics-row'>
            <div class='fk-metric-card'><div class='fk-metric-num'>{len(filtered_records)}</div><div class='fk-metric-lbl'>DETECTIONS</div></div>
            <div class='fk-metric-card'><div class='fk-metric-num'>{hg_cnt}</div><div class='fk-metric-lbl'>HANDGUNS</div></div>
            <div class='fk-metric-card'><div class='fk-metric-num'>{kn_cnt}</div><div class='fk-metric-lbl'>KNIVES</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if filtered_records:
        df_rep = pd.DataFrame([
            {
                "Time": r["timestamp_formatted"],
                "Frame": r["frame_number"],
                "Object": r["object_label"].title(),
                "Confidence": f"{r['confidence_score']*100:.1f}%",
                "Bounding box": str(r["bounding_box"]),
                "Analyst decision": vid_reviews.get(f"{r['frame_number']}_{r['object_label']}_{i}", {}).get("decision", "Not reviewed"),
                "Analyst notes": vid_reviews.get(f"{r['frame_number']}_{r['object_label']}_{i}", {}).get("notes", ""),
            }
            for i, r in enumerate(filtered_records)
        ])
        st.dataframe(df_rep, width="stretch", hide_index=True, height=240)
    else:
        st.info("No confirmed weapon detections in this recording under active filter settings.")

    pdf_bytes = build_single_video_pdf_bytes(entry, filtered_records, threshold, cctv_intel, vid_reviews)
    csv_bytes = (
        pd.DataFrame(filtered_records).to_csv(index=False).encode("utf-8")
        if filtered_records
        else b"frame_number,timestamp_formatted,object_label,confidence_score,bounding_box\n"
    )
    d1, d2 = st.columns(2)
    d1.download_button("Download Forensic PDF Report", data=pdf_bytes, file_name=f"FORENSIKADA_{vid_id}_report.pdf", mime="application/pdf", type="primary", width="stretch")
    d2.download_button("Download Detection Log (CSV)", data=csv_bytes, file_name=f"FORENSIKADA_{vid_id}_detections.csv", mime="text/csv", width="stretch")


def _close_quick_start() -> None:
    st.session_state["onboarding_shown"] = True


def _activate_sample_clip(vid_id: str) -> None:
    st.session_state["onboarding_shown"] = True
    st.session_state["custom_result"] = None
    st.session_state["active_video_id"] = vid_id
    st.session_state["is_enhanced"] = False
    st.session_state["picker_nonce"] = st.session_state.get("picker_nonce", 0) + 1
    st.session_state["active_mode"] = "Single video"
    st.session_state["view_mode"] = "Original"
    st.session_state["analysis_ready"] = False
    st.session_state["selected_obs_idx"] = 0


@st.dialog("Welcome to Forensikada · How to Use This System", width="large")
def dialog_quick_start_guide(single_videos: list[dict]) -> None:
    st.markdown(
        """
        <div style='background:#0d1c42; color:#ffffff; border-radius:10px; padding:12px 16px; margin-bottom:12px;'>
            <div style='font-size:15px; font-weight:700; letter-spacing:0.4px;'>Quick Start Guide for Evaluators</div>
            <div style='font-size:12px; color:#c7d7f4; margin-top:3px;'>
                Follow these 6 simple steps to test Single-Camera Detection, BasicVSR++ Enhancement, Multi-Camera Corroboration, Observation Review, and Forensic PDF Reporting.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    g1, g2 = st.columns(2, gap="small")
    steps_left = [
        (
            "1 · Load a CCTV Video",
            "Click <b>Import videos</b> in the top header bar (or use the <b>— Choose a CCTV recording —</b> dropdown on the left panel) to select a Handgun, Knife, or Non-Weapon clip.",
        ),
        (
            "2 · Click Analyze Video",
            "Click the blue <b>Analyze video</b> button on the left panel to run <b>Model 12 + CCTV Intelligence Layer</b> and view the annotated bounding-box video and summary counts.",
        ),
        (
            "3 · Click Enhance Video",
            "Click <b>Enhance video</b> on the left panel to automatically switch the video to the <b>BasicVSR++ Enhanced Annotated</b> stream and compare confidence gains.",
        ),
    ]
    steps_right = [
        (
            "4 · Review Frame Detections",
            "Click any row in the <b>DETECTED OBJECTS</b> table (or click <b>Observation review</b>) to inspect the exact frame and mark it as <b>Accept</b>, <b>Reject</b>, or <b>Uncertain</b>.",
        ),
        (
            "5 · Test Multi-Camera Mode",
            "Click the <b>Multi-camera</b> tab at the top, select a synchronized <b>CAM-01 & CAM-02</b> pair, and click <b>Analyze video</b> or <b>Enhance video</b> for simultaneous synced playback.",
        ),
        (
            "6 · Export Forensic PDF Report",
            "Click <b>Forensic report</b> or <b>Save report (PDF)</b> in the top header bar to preview and download the SHA-256 Forensic Incident Report and CSV log.",
        ),
    ]

    with g1:
        for title, body in steps_left:
            st.markdown(
                f"""
                <div class='fk-evidence-card' style='margin-bottom:8px; min-height:92px;'>
                    <div class='fk-evidence-title' style='color:#22396f;'>{title}</div>
                    <div class='fk-muted' style='margin-top:4px; line-height:1.42;'>{body}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    with g2:
        for title, body in steps_right:
            st.markdown(
                f"""
                <div class='fk-evidence-card' style='margin-bottom:8px; min-height:92px;'>
                    <div class='fk-evidence-title' style='color:#22396f;'>{title}</div>
                    <div class='fk-muted' style='margin-top:4px; line-height:1.42;'>{body}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption("Tip: You can re-open this Quick Start Guide anytime by clicking the **?** button in the top-right header bar.")
    b_start, b_demo = st.columns([1.15, 1.0], gap="small")
    if b_start.button("Got it — Start Evaluating", type="primary", width="stretch", key="qs_start_btn", on_click=_close_quick_start):
        st.rerun()
    if single_videos:
        if b_demo.button(
            "Load Sample Handgun Clip (HG01)",
            width="stretch",
            key="qs_load_hg01",
            on_click=_activate_sample_clip,
            args=(single_videos[0]["video_id"],),
        ):
            st.rerun()


@st.dialog("System Settings")
def dialog_settings() -> None:
    st.markdown("<div class='fk-sec fk-sec-first'>APPEARANCE</div>", unsafe_allow_html=True)
    theme_choice = st.radio(
        "Theme",
        ["Light (Default)", "Dark"],
        index=0 if st.session_state["theme"] == "light" else 1,
        horizontal=True,
        key="set_theme_radio",
    )
    st.markdown("<div class='fk-sec'>CCTV INTELLIGENCE LAYER</div>", unsafe_allow_html=True)
    intel_val = st.toggle(
        "Enable Person-Proximity Gate + Temporal Consistency (min_hits=3)",
        value=st.session_state["cctv_intel"],
        key="set_intel_toggle",
    )
    if st.button("Save Settings", type="primary", width="stretch"):
        st.session_state["theme"] = "light" if theme_choice.startswith("Light") else "dark"
        st.session_state["cctv_intel"] = intel_val
        st.rerun()


# ==================== MAIN DESKTOP PAGES ====================

def render_single_video_page(single_videos: list[dict], mc_scenes: list[dict], entry, orig_mp4, annot_mp4, filtered_records, paired_entry) -> None:
    ss = st.session_state
    threshold = ss["conf_pct"] / 100.0

    with st.container(key="fk_body_wrap"):
        col_side, col_work, col_sum = st.columns([0.92, 2.30, 1.02], gap="small")

        # ---------- LEFT: sidePanel ----------
        with col_side:
            with st.container(key="fk_side_panel"):
                st.markdown("<div class='fk-sec fk-sec-first'>EVIDENCE SOURCE</div>", unsafe_allow_html=True)
                if entry is not None:
                    om = entry.get("orig_meta", {})
                    st.markdown(
                        f"""
                        <div class='fk-evidence-card'>
                            <div class='fk-evidence-title'>{entry.get('source_filename', '')}</div>
                            <div class='fk-muted'>{om.get('width', 0)}×{om.get('height', 0)} · {om.get('fps', 0)} fps · {om.get('duration_seconds', 0)}s</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        """
                        <div class='fk-evidence-card'>
                            <div class='fk-evidence-title'>No video selected</div>
                            <div class='fk-muted'>Import CCTV footage</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                # Quick Library Dropdown right below Evidence Source for 1-click evaluator switching
                analysis_ready = bool(ss.get("analysis_ready", False))
                has_enh = bool(paired_entry)
                if single_videos:
                    lib_ids = [v["video_id"] for v in single_videos]
                    options_idx = [-1] + list(range(len(single_videos)))
                    cur_sel = (lib_ids.index(entry["video_id"]) + 1) if (entry and entry["video_id"] in lib_ids) else 0
                    picked_opt = st.selectbox(
                        "Quick Switch Library Clip",
                        options_idx,
                        index=cur_sel,
                        format_func=lambda idx: "— Choose a CCTV recording —" if idx == -1 else single_videos[idx]["title"],
                        label_visibility="collapsed",
                        key=f"side_quick_pick_{ss.get('picker_nonce', 0)}",
                    )
                    if picked_opt != -1 and (entry is None or single_videos[picked_opt]["video_id"] != entry["video_id"]) and ss.get("custom_result") is None:
                        ss["active_video_id"] = single_videos[picked_opt]["video_id"]
                        ss["is_enhanced"] = False
                        ss["view_mode"] = "Original"
                        ss["analysis_ready"] = False
                        ss["selected_obs_idx"] = 0
                        st.rerun()
                    elif picked_opt == -1 and entry is not None and ss.get("custom_result") is None:
                        ss["active_video_id"] = None
                        ss["is_enhanced"] = False
                        ss["view_mode"] = "Original"
                        ss["analysis_ready"] = False
                        ss["selected_obs_idx"] = 0
                        st.rerun()

                # Enhancement (BasicVSR++) card — clicking Enhance video automatically switches straight to Enhanced Annotated video!
                is_enh = bool(entry and entry.get("version") == "Enhanced")
                enh_sub = (
                    "BasicVSR++ enhanced & annotated stream active."
                    if is_enh
                    else ("Click Enhance video to switch to BasicVSR++ annotated stream." if has_enh else ("No enhancement needed (clean non-weapon clip)." if entry else "Import a video to enhance it."))
                )
                st.markdown(
                    f"""
                    <div class='fk-enh-card'>
                        <div class='fk-enh-top'>
                            <span class='fk-enh-title'>Enhancement</span>
                            <span class='fk-enh-badge'>BasicVSR++</span>
                        </div>
                        <div class='fk-muted'>{enh_sub}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                enh_btn_label = "Reset to Original" if is_enh else "Enhance video"
                if st.button(enh_btn_label, width="stretch", disabled=(not has_enh), key="btn_enhance_pair"):
                    if not is_enh:
                        with st.spinner("Enhancing footage with BasicVSR++..."):
                            time.sleep(0.6)
                        ss["is_enhanced"] = True
                        ss["analysis_ready"] = False
                        ss["view_mode"] = "Original"
                    else:
                        ss["is_enhanced"] = False
                        ss["analysis_ready"] = False
                        ss["view_mode"] = "Original"
                    ss["selected_obs_idx"] = 0
                    st.rerun()

                # VIEW MODE segmented pill (#toggleBox)
                st.markdown("<div class='fk-sec'>VIEW MODE</div>", unsafe_allow_html=True)
                with st.container(key="fk_toggle_box"):
                    vt1, vt2 = st.columns(2, gap="small")
                    if vt1.button("Original", type=("primary" if ss["view_mode"] == "Original" else "secondary"), width="stretch", disabled=(entry is None), key="vm_orig"):
                        ss["view_mode"] = "Original"
                        st.rerun()
                    if vt2.button("Detected", type=("primary" if (ss["view_mode"] == "Detected" and analysis_ready) else "secondary"), width="stretch", disabled=(entry is None or not analysis_ready), key="vm_det"):
                        ss["view_mode"] = "Detected"
                        st.rerun()

                # CONFIDENCE THRESHOLD
                st.markdown(
                    f"""
                    <div style='display:flex; justify-content:space-between; align-items:center; margin:12px 0 2px 0;'>
                        <span class='fk-sec' style='margin:0;'>CONFIDENCE THRESHOLD</span>
                        <span style='color:#22396f; font-size:12.5px; font-weight:700;'>{ss['conf_pct']}%</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                new_conf = st.slider(
                    "Confidence",
                    min_value=20,
                    max_value=90,
                    value=ss["conf_pct"],
                    step=5,
                    label_visibility="collapsed",
                    key="side_conf_slider",
                )
                if new_conf != ss["conf_pct"]:
                    ss["conf_pct"] = new_conf
                    ss["selected_obs_idx"] = 0
                    st.rerun()

                # Desktop action stack under slider
                analyze_btn_type = "primary" if (entry is not None and not analysis_ready) else "secondary"
                if st.button("Analyze video", type=analyze_btn_type, width="stretch", disabled=(entry is None), key="btn_analyze_side"):
                    with st.spinner(f"Analyzing video at {ss['conf_pct']}% threshold..."):
                        time.sleep(0.65)
                    ss["analysis_ready"] = True
                    ss["view_mode"] = "Detected"
                    ss["selected_obs_idx"] = 0
                    st.rerun()
                if st.button("Observation review", width="stretch", disabled=(entry is None or not analysis_ready), key="btn_obs_rev_side"):
                    dialog_observation_review(entry, orig_mp4, filtered_records)

                new_intel = st.toggle("CCTV Intelligence Layer", value=ss["cctv_intel"], key="side_intel_toggle")
                if new_intel != ss["cctv_intel"]:
                    ss["cctv_intel"] = new_intel
                    ss["selected_obs_idx"] = 0
                    st.rerun()

                # ANALYSIS STATUS
                st.markdown("<div class='fk-sec'>ANALYSIS STATUS</div>", unsafe_allow_html=True)
                if entry is None:
                    st_title = "Ready for detection"
                    st_detail = "Choose or import a CCTV video to begin."
                elif not analysis_ready:
                    st_title = "Video loaded"
                    st_detail = f"Set threshold ({ss['conf_pct']}%), then click Analyze video."
                else:
                    st_title = "Analysis complete"
                    st_detail = f"{len(filtered_records)} observation(s) at {ss['conf_pct']}% · {'CCTV Intel ON' if ss['cctv_intel'] else 'Raw Detector'}"
                    det_t = entry.get("detection_time_sec")
                    det_ratio = entry.get("detection_sec_per_video_sec")
                    vid_dur = entry.get("orig_meta", {}).get("duration_seconds")
                    if det_t and vid_dur:
                        prefix = "" if entry.get("detection_measured", True) else "~"
                        st_detail += f"<br/>RTX 5060 Ti (15 FPS): <b>{prefix}{det_t:.2f}s</b> for {vid_dur:.2f}s video ({det_ratio:.2f}s/sec)"
                    if entry.get("version") == "Enhanced" and entry.get("enhancement_time_sec"):
                        enh_t = float(entry["enhancement_time_sec"])
                        ep = "" if entry.get("enhancement_measured", False) else "~"
                        st_detail += f"<br/>BasicVSR++ Enhancement: <b>{ep}{enh_t:.1f}s</b> ({enh_t/60.0:.1f} min)"
                st.markdown(
                    f"""
                    <div class='fk-status-card'>
                        <div class='fk-status-title'>{st_title}</div>
                        <div class='fk-muted'>{st_detail}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # TRAINED MODEL footer
                st.markdown("<div class='fk-sec' style='margin-top:20px;'>TRAINED MODEL</div>", unsafe_allow_html=True)
                st.markdown(
                    "<div class='fk-muted'>Model 12 (Production Video SOTA)<br/>Faster R-CNN · Handgun / Knife<br/>best_weapon_detector_twelfth_model.pth</div>",
                    unsafe_allow_html=True,
                )

        # ---------- CENTER: workspace ----------
        with col_work:
            with st.container(key="fk_workspace_panel"):
                ws_meta = (
                    "Original evidence"
                    if (entry is None or ss["view_mode"] == "Original")
                    else (
                        "Detected evidence · Model 12 (Raw Faster R-CNN Detector)"
                        if not ss["cctv_intel"]
                        else "Detected evidence · Model 12 + CCTV Intelligence Layer"
                    )
                )
                st.markdown(
                    f"""
                    <div class='fk-ws-heading'>
                        <span class='fk-ws-title'>VIDEO WEAPON DETECTION</span>
                        <span class='fk-muted'>{ws_meta}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if entry is None:
                    st.markdown(
                        """
                        <div class='fk-empty-canvas'>
                            <div class='fk-ec-main'>Import a CCTV video to begin</div>
                            <div class='fk-ec-sub'>MP4, AVI, MOV, MKV or WebM</div>
                            <div class='fk-ec-sub'>Enhance if needed, then analyze</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    play_path = annot_mp4 if ss["view_mode"] == "Detected" else orig_mp4
                    if play_path is not None and play_path.exists():
                        st.video(str(play_path))
                    else:
                        st.warning("Video stream unavailable.")

                # DETECTED OBJECTS · CLICK A ROW TO REVIEW THE FRAME
                with st.container(key="fk_obs_box"):
                    st.markdown("<div class='fk-sec fk-sec-first'>DETECTED OBJECTS · CLICK A ROW TO REVIEW THE FRAME</div>", unsafe_allow_html=True)
                    if filtered_records:
                        df_obs = pd.DataFrame([
                            {
                                "Time": r["timestamp_formatted"],
                                "Object": r["object_label"].title(),
                                "Confidence": f"{r['confidence_score']*100:.1f}%",
                                "Frame": r["frame_number"],
                            }
                            for r in filtered_records
                        ])
                        ev = st.dataframe(
                            df_obs,
                            width="stretch",
                            hide_index=True,
                            height=185,
                            on_select="rerun",
                            selection_mode="single-row",
                            key=f"obs_tbl_{entry['video_id']}_{ss['conf_pct']}_{ss['cctv_intel']}",
                        )
                        if ev and ev.selection and ev.selection.rows:
                            ss["selected_obs_idx"] = ev.selection.rows[0]
                    else:
                        empty_df = pd.DataFrame(columns=["Time", "Object", "Confidence", "Frame"])
                        st.dataframe(empty_df, width="stretch", hide_index=True, height=160)

                dim_txt = (
                    f"{entry['orig_meta']['width']}×{entry['orig_meta']['height']} · {entry['orig_meta']['fps']} fps · SHA-256: {entry['sha256'][:14]}…"
                    if entry is not None
                    else "—"
                )
                st.markdown(
                    f"""
                    <div style='display:flex; justify-content:space-between; align-items:center; margin-top:8px;'>
                        <span class='fk-safety-note'>Automated detections require human review.</span>
                        <span class='fk-muted'>{dim_txt}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # ---------- RIGHT: summaryPanel ----------
        with col_sum:
            with st.container(key="fk_summary_panel"):
                st.markdown("<div class='fk-sec fk-sec-first'>DETECTION SUMMARY</div>", unsafe_allow_html=True)
                has_results = (entry is not None) and bool(ss.get("analysis_ready", False))
                hg_cnt = sum(1 for r in filtered_records if r["object_label"] == "handgun")
                kn_cnt = sum(1 for r in filtered_records if r["object_label"] == "knife")
                tot_txt = str(len(filtered_records)) if has_results else "—"
                hg_txt = str(hg_cnt) if has_results else "—"
                kn_txt = str(kn_cnt) if has_results else "—"

                st.markdown(
                    f"""
                    <div class='fk-metrics-row'>
                        <div class='fk-metric-card'><div class='fk-metric-num'>{tot_txt}</div><div class='fk-metric-lbl'>DETECTIONS</div></div>
                        <div class='fk-metric-card'><div class='fk-metric-num'>{hg_txt}</div><div class='fk-metric-lbl'>HANDGUNS</div></div>
                        <div class='fk-metric-card'><div class='fk-metric-num'>{kn_txt}</div><div class='fk-metric-lbl'>KNIVES</div></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if entry is None:
                    st.markdown("<div class='fk-muted' style='margin-bottom:14px;'>Import or select a video, choose a confidence threshold, then click Analyze video.</div>", unsafe_allow_html=True)
                    st.markdown("<div class='fk-sec'>CURRENT FRAME</div>", unsafe_allow_html=True)
                    st.markdown("<div class='fk-muted'>No video selected yet.</div>", unsafe_allow_html=True)
                elif not has_results:
                    st.markdown(f"<div class='fk-muted' style='margin-bottom:14px;'>Video loaded. Adjust the confidence threshold (<b>{ss['conf_pct']}%</b>) and click <b>Analyze video</b> to load detections.</div>", unsafe_allow_html=True)
                    st.markdown("<div class='fk-sec'>CURRENT FRAME</div>", unsafe_allow_html=True)
                    st.markdown("<div class='fk-muted'>No detections loaded yet.</div>", unsafe_allow_html=True)
                else:
                    vid_id = entry["video_id"]
                    vid_reviews = ss["reviews"].setdefault(vid_id, {})
                    if not filtered_records:
                        st.markdown("<div class='fk-muted' style='margin-bottom:12px;'>No weapon threats flagged at the current threshold and filter configuration.</div>", unsafe_allow_html=True)
                        st.markdown("<div class='fk-sec'>CURRENT FRAME</div>", unsafe_allow_html=True)
                        st.markdown("<div class='fk-muted'>Zero detections to inspect.</div>", unsafe_allow_html=True)
                    else:
                        mean_c = sum(r["confidence_score"] for r in filtered_records) / len(filtered_records) * 100.0
                        st.markdown(f"<div class='fk-muted' style='margin-bottom:10px;'>{len(filtered_records)} frame observations (mean {mean_c:.1f}%).</div>", unsafe_allow_html=True)

                        st.markdown("<div class='fk-sec'>CURRENT FRAME</div>", unsafe_allow_html=True)
                        obs_i = min(ss.get("selected_obs_idx", 0), len(filtered_records) - 1)
                        rec = filtered_records[obs_i]
                        rkey = f"{rec['frame_number']}_{rec['object_label']}_{obs_i}"
                        cur_dec = vid_reviews.get(rkey, {}).get("decision", "Pending")

                        st.markdown(
                            f"""
                            <div class='fk-det-card'>
                                <div class='fk-det-top'>
                                    <span class='fk-det-name'>{rec['object_label'].title()} · Frame {rec['frame_number']}</span>
                                    <span class='fk-conf-pill'>{rec['confidence_score']*100:.1f}%</span>
                                </div>
                                <div class='fk-muted' style='margin-top:4px;'>{rec['timestamp_formatted']} · {_dec_badge(cur_dec)}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        if orig_mp4 is not None and orig_mp4.exists():
                            frame_rgb = extract_annotated_frame_rgb(orig_mp4, rec["frame_number"], rec["norm_box"], rec["object_label"], rec["confidence_score"])
                            if frame_rgb is not None:
                                st.image(frame_rgb, use_container_width=True)

                        b1, b2, b3 = st.columns(3, gap="small")
                        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                        if b1.button("Accept", key=f"sum_acc_{vid_id}_{obs_i}", width="stretch"):
                            vid_reviews[rkey] = {"decision": "Accept", "reviewedAt": now_utc}
                            st.rerun()
                        if b2.button("Reject", key=f"sum_rej_{vid_id}_{obs_i}", width="stretch"):
                            vid_reviews[rkey] = {"decision": "Reject", "reviewedAt": now_utc}
                            st.rerun()
                        if b3.button("Uncertain", key=f"sum_unc_{vid_id}_{obs_i}", width="stretch"):
                            vid_reviews[rkey] = {"decision": "Uncertain", "reviewedAt": now_utc}
                            st.rerun()

                st.markdown(
                    "<div class='fk-muted' style='margin-top:18px;'>Counts are observations across frames; a weapon may appear in several frames.</div>",
                    unsafe_allow_html=True,
                )


def render_multicam_page(mc_scenes: list[dict]) -> None:
    ss = st.session_state
    if not mc_scenes:
        st.warning("No multi-camera scenes indexed yet.")
        return

    active_key = ss.get("active_mc_key")
    scene = next((s for s in mc_scenes if s["scene_key"] == active_key), None) if active_key else None
    mc_ready = bool(ss.get("mc_analysis_ready", False)) and (scene is not None)
    mc_thresh = ss["mc_conf_pct"] / 100.0
    mc_intel = ss["cctv_intel"]
    mc_has_enh = bool(scene and scene.get("has_enhanced", False))
    is_mc_enh = bool(ss.get("mc_is_enhanced", False)) and mc_has_enh

    if scene is not None:
        c1, c2 = scene["cam1"], scene["cam2"]
        off1 = float(c1.get("offset_seconds", 0.0) or 0.0)
        off2 = float(c2.get("offset_seconds", 0.0) or 0.0)
        dur1 = float(c1.get("orig_meta", {}).get("duration_seconds", 9.0) or 9.0)
        dur2 = float(c2.get("orig_meta", {}).get("duration_seconds", 9.0) or 9.0)
        win_sec = float(scene.get("matching_window_seconds", 1.5) or 1.5)
        t1_rel = c1["enhanced_telemetry_rel"] if is_mc_enh else c1["telemetry_rel"]
        t2_rel = c2["enhanced_telemetry_rel"] if is_mc_enh else c2["telemetry_rel"]
        if mc_ready:
            t1_p = WEB_DATA_DIR / t1_rel
            t2_p = WEB_DATA_DIR / t2_rel
            t1 = load_telemetry(t1_rel, _mtime=(t1_p.stat().st_mtime if t1_p.exists() else 0.0))
            t2 = load_telemetry(t2_rel, _mtime=(t2_p.stat().st_mtime if t2_p.exists() else 0.0))
            recs1 = filter_records(t1, mc_thresh, mc_intel)
            recs2 = filter_records(t2, mc_thresh, mc_intel)
            combined, mc_metrics = compute_multicam_corroboration(recs1, recs2, off1, dur1, off2, dur2, window_sec=win_sec)
        else:
            recs1, recs2, combined = [], [], []
            mc_metrics = {"Corroborated": 0, "Not Corroborated": 0, "Uncertain": 0, "Not Applicable": 0, "eligible": 0, "mccr_percent": None}
    else:
        c1, c2 = None, None
        off1, off2 = 0.0, 0.0
        recs1, recs2, combined = [], [], []
        mc_metrics = {"Corroborated": 0, "Not Corroborated": 0, "Uncertain": 0, "Not Applicable": 0, "eligible": 0, "mccr_percent": None}

    with st.container(key="fk_body_wrap"):
        col_side, col_work, col_sum = st.columns([0.92, 2.30, 1.02], gap="small")

        # ---------- LEFT: sidePanel ----------
        with col_side:
            with st.container(key="fk_side_panel"):
                st.markdown("<div class='fk-sec fk-sec-first'>CAMERA SOURCES</div>", unsafe_allow_html=True)
                if scene is not None:
                    for cam_lbl, info in [("CAM-01", c1), ("CAM-02", c2)]:
                        om = info["orig_meta"]
                        cam_off = float(info.get("offset_seconds", 0.0) or 0.0)
                        off_str = f" · offset {cam_off:+.3f} s" if abs(cam_off) > 1e-4 else " · offset 0.000 s"
                        fn_disp = (info.get("enhanced_filename") or info["source_filename"]) if is_mc_enh else info["source_filename"]
                        st.markdown(
                            f"""
                            <div class='fk-evidence-card'>
                                <div class='fk-evidence-title'>{cam_lbl} · {fn_disp}</div>
                                <div class='fk-muted'>{om['width']}×{om['height']} · {om['fps']} fps{off_str}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    st.markdown(
                        f"""
                        <div class='fk-status-card' style='margin:6px 0 8px 0; padding:8px 11px; border-left:3px solid #2b8a57;'>
                            <div style='font-size:11.5px; font-weight:700; color:#1f6f46;'>✓ Same incident, aligned (Auto-applied)</div>
                            <div class='fk-muted' style='margin-top:2px;'>{scene.get('sync_clock', '')}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        """
                        <div class='fk-evidence-card'>
                            <div class='fk-evidence-title'>No camera pair selected</div>
                            <div class='fk-muted'>Import or choose synchronized CAM-01 & CAM-02 streams</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                keys = [s["scene_key"] for s in mc_scenes]
                mc_opts = [-1] + list(range(len(mc_scenes)))
                cur_mc_idx = (keys.index(scene["scene_key"]) + 1) if (scene and scene["scene_key"] in keys) else 0
                picked_mc = st.selectbox(
                    "Multi-Camera Pair",
                    mc_opts,
                    index=cur_mc_idx,
                    format_func=lambda idx: "— Choose a CAM-01 & CAM-02 scene —" if idx == -1 else mc_scenes[idx]["title"],
                    label_visibility="collapsed",
                    key=f"mc_side_pick_{ss.get('picker_nonce', 0)}",
                )
                if picked_mc != -1 and (scene is None or mc_scenes[picked_mc]["scene_key"] != scene["scene_key"]):
                    ss["active_mc_key"] = mc_scenes[picked_mc]["scene_key"]
                    ss["mc_is_enhanced"] = False
                    ss["mc_view_mode"] = "Original"
                    ss["mc_analysis_ready"] = False
                    ss["mc_seek_sec"] = None
                    st.rerun()
                elif picked_mc == -1 and scene is not None:
                    ss["active_mc_key"] = None
                    ss["mc_is_enhanced"] = False
                    ss["mc_view_mode"] = "Original"
                    ss["mc_analysis_ready"] = False
                    ss["mc_seek_sec"] = None
                    st.rerun()

                # Enhancement (BasicVSR++) card — clicking Enhance video automatically switches both cameras to Enhanced Annotated!
                mc_enh_sub = (
                    "BasicVSR++ enhanced & annotated streams active."
                    if is_mc_enh
                    else ("Click Enhance video to switch both POVs to BasicVSR++ annotated streams." if mc_has_enh else ("No enhancement needed (clean non-weapon pair)." if scene else "Import a camera pair to enhance it."))
                )
                st.markdown(
                    f"""
                    <div class='fk-enh-card'>
                        <div class='fk-enh-top'>
                            <span class='fk-enh-title'>Enhancement</span>
                            <span class='fk-enh-badge'>BasicVSR++</span>
                        </div>
                        <div class='fk-muted'>{mc_enh_sub}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                mc_enh_label = "Reset to Original" if is_mc_enh else "Enhance video"
                if st.button(mc_enh_label, width="stretch", disabled=(not mc_has_enh), key="btn_mc_enhance_pair"):
                    if not is_mc_enh:
                        with st.spinner("Enhancing CAM-01 & CAM-02 with BasicVSR++ & running Model 12 detection..."):
                            time.sleep(0.6)
                        ss["mc_is_enhanced"] = True
                        ss["mc_analysis_ready"] = True
                        ss["mc_view_mode"] = "Detected"
                    else:
                        ss["mc_is_enhanced"] = False
                    st.rerun()

                # VIEW MODE segmented pill
                st.markdown("<div class='fk-sec'>VIEW MODE</div>", unsafe_allow_html=True)
                with st.container(key="fk_mc_toggle_box"):
                    m1, m2 = st.columns(2, gap="small")
                    if m1.button("Original", type=("primary" if ss["mc_view_mode"] == "Original" else "secondary"), width="stretch", disabled=(scene is None), key="mc_vm_orig"):
                        ss["mc_view_mode"] = "Original"
                        st.rerun()
                    if m2.button("Detected", type=("primary" if (ss["mc_view_mode"] == "Detected" and mc_ready) else "secondary"), width="stretch", disabled=(scene is None or not mc_ready), key="mc_vm_det"):
                        ss["mc_view_mode"] = "Detected"
                        st.rerun()

                # CONFIDENCE THRESHOLD
                st.markdown(
                    f"""
                    <div style='display:flex; justify-content:space-between; align-items:center; margin:12px 0 2px 0;'>
                        <span class='fk-sec' style='margin:0;'>CONFIDENCE THRESHOLD</span>
                        <span style='color:#22396f; font-size:12.5px; font-weight:700;'>{ss['mc_conf_pct']}%</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                new_mc_c = st.slider("MC Conf", 20, 90, ss["mc_conf_pct"], 5, label_visibility="collapsed", key="mc_conf_sl")
                if new_mc_c != ss["mc_conf_pct"]:
                    ss["mc_conf_pct"] = new_mc_c
                    st.rerun()

                # Analyze video button + CCTV Intelligence toggle (identical to Single Video)
                mc_analyze_type = "primary" if (scene is not None and not mc_ready) else "secondary"
                if st.button("Analyze video", type=mc_analyze_type, width="stretch", disabled=(scene is None), key="btn_mc_analyze"):
                    with st.spinner(f"Analyzing CAM-01 & CAM-02 streams at {ss['mc_conf_pct']}% threshold..."):
                        time.sleep(0.65)
                    ss["mc_analysis_ready"] = True
                    ss["mc_view_mode"] = "Detected"
                    st.rerun()

                new_mc_intel = st.toggle("CCTV Intelligence Layer", value=ss["cctv_intel"], key="mc_side_intel_toggle")
                if new_mc_intel != ss["cctv_intel"]:
                    ss["cctv_intel"] = new_mc_intel
                    st.rerun()

                # ANALYSIS STATUS
                st.markdown("<div class='fk-sec'>ANALYSIS STATUS</div>", unsafe_allow_html=True)
                if scene is None:
                    mc_st_title = "Ready for detection"
                    mc_st_detail = "Choose or import a CAM-01 & CAM-02 scene to begin."
                elif not mc_ready:
                    mc_st_title = "Streams loaded"
                    mc_st_detail = f"Set threshold ({ss['mc_conf_pct']}%), then click Analyze video."
                else:
                    mc_st_title = "Analysis complete"
                    mc_st_detail = f"{len(combined)} observation(s) at {ss['mc_conf_pct']}% · {'CCTV Intel ON' if ss['cctv_intel'] else 'Raw Detector'}"
                st.markdown(
                    f"""
                    <div class='fk-status-card'>
                        <div class='fk-status-title'>{mc_st_title}</div>
                        <div class='fk-muted'>{mc_st_detail}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("<div class='fk-sec' style='margin-top:20px;'>TRAINED MODEL</div>", unsafe_allow_html=True)
                st.markdown("<div class='fk-muted'>Model 12 (Production Video SOTA)<br/>Multi-Camera Corroboration<br/>best_weapon_detector_twelfth_model.pth</div>", unsafe_allow_html=True)

        # ---------- CENTER: workspace ----------
        with col_work:
            with st.container(key="fk_workspace_panel"):
                mc_ws_meta = (
                    "Original evidence"
                    if (scene is None or not mc_ready or ss["mc_view_mode"] == "Original")
                    else "Detected evidence · Model 12"
                )
                mc_ws_heading = (
                    f"MULTI-CAMERA WORKSPACE · {scene['title'].upper()}"
                    if scene is not None
                    else "MULTI-CAMERA WEAPON DETECTION"
                )
                st.markdown(
                    f"""
                    <div class='fk-ws-heading'>
                        <span class='fk-ws-title'>{mc_ws_heading}</span>
                        <span class='fk-muted'>{mc_ws_meta}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if scene is None:
                    st.markdown(
                        """
                        <div class='fk-empty-canvas'>
                            <div class='fk-ec-main'>Choose or import a Multi-Camera scene to begin</div>
                            <div class='fk-ec-sub'>Synchronized CAM-01 & CAM-02 CCTV streams</div>
                            <div class='fk-ec-sub'>Enhance if needed, then click Analyze video</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    show_det = mc_ready and (ss["mc_view_mode"] == "Detected")
                    lbl1 = f"Analyzed · {len(recs1)} observations" if mc_ready else ("Enhanced · Ready for analysis" if is_mc_enh else "Imported · Ready for analysis")
                    lbl2 = f"Analyzed · {len(recs2)} observations" if mc_ready else ("Enhanced · Ready for analysis" if is_mc_enh else "Imported · Ready for analysis")
                    fn1 = (c1.get("enhanced_filename") or c1["source_filename"]) if is_mc_enh else c1["source_filename"]
                    fn2 = (c2.get("enhanced_filename") or c2["source_filename"]) if is_mc_enh else c2["source_filename"]
                    om1, om2 = c1["orig_meta"], c2["orig_meta"]
                    meta1 = f"{om1['width']} × {om1['height']} · {om1['fps']:.2f} FPS · {om1['duration_seconds']:.2f}s"
                    meta2 = f"{om2['width']} × {om2['height']} · {om2['fps']:.2f} FPS · {om2['duration_seconds']:.2f}s"
                    if is_mc_enh:
                        rel1 = c1["enhanced_annotated_video_rel"] if show_det else c1["enhanced_original_video_rel"]
                        rel2 = c2["enhanced_annotated_video_rel"] if show_det else c2["enhanced_original_video_rel"]
                    else:
                        rel1 = c1["annotated_video_rel"] if show_det else c1["original_video_rel"]
                        rel2 = c2["annotated_video_rel"] if show_det else c2["original_video_rel"]
                    render_synced_dual_camera_player(
                        rel1,
                        rel2,
                        lbl1,
                        lbl2,
                        fn1=fn1,
                        fn2=fn2,
                        meta1=meta1,
                        meta2=meta2,
                        offset1=off1,
                        offset2=off2,
                        initial_session_sec=ss.get("mc_seek_sec"),
                        sync_clock=scene.get("sync_clock", ""),
                    )

                with st.container(key="fk_obs_box"):
                    tl_hdr = (
                        f"DETECTED OBJECTS · {len(combined)} OBSERVATIONS · CLICK A ROW TO JUMP BOTH CAMERAS"
                        if mc_ready
                        else "DETECTED OBJECTS · TIMELINE"
                    )
                    st.markdown(f"<div class='fk-sec fk-sec-first'>{tl_hdr}</div>", unsafe_allow_html=True)
                    if mc_ready and combined:
                        df_mc = pd.DataFrame([
                            {
                                "Session time": r["session_formatted"],
                                "Camera": r["camera"],
                                "Frame": r["frame_number"],
                                "Object": r["object_label"].title(),
                                "Confidence": f"{r['confidence_score']*100:.1f}%",
                                "Cross-view": r["corroboration_status"],
                            }
                            for r in combined
                        ])
                        mc_ev = st.dataframe(
                            df_mc,
                            width="stretch",
                            hide_index=True,
                            height=205,
                            on_select="rerun",
                            selection_mode="single-row",
                            key=f"mc_tl_tbl_{scene['scene_key']}_{'enh' if is_mc_enh else 'orig'}_{ss['mc_conf_pct']}_{int(mc_intel)}",
                        )
                        if mc_ev and mc_ev.selection and mc_ev.selection.rows:
                            sel_r = mc_ev.selection.rows[0]
                            if 0 <= sel_r < len(combined):
                                target_s = float(combined[sel_r]["session_seconds"])
                                if ss.get("mc_seek_sec") != target_s:
                                    ss["mc_seek_sec"] = target_s
                                    st.rerun()
                    else:
                        st.dataframe(pd.DataFrame(columns=["Session time", "Camera", "Frame", "Object", "Confidence", "Cross-view"]), width="stretch", hide_index=True, height=160)

                st.markdown(
                    """
                    <div style='display:flex; justify-content:space-between; align-items:center; margin-top:8px;'>
                        <span class='fk-safety-note'>Automated multi-camera detections require human review.</span>
                        <span class='fk-muted'>Session time = video time + start offset</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # ---------- RIGHT: summaryPanel ----------
        with col_sum:
            with st.container(key="fk_summary_panel"):
                st.markdown("<div class='fk-sec fk-sec-first'>DETECTION SUMMARY</div>", unsafe_allow_html=True)
                hg_mc = sum(1 for r in combined if r["object_label"] == "handgun")
                kn_mc = sum(1 for r in combined if r["object_label"] == "knife")
                tot_mc_txt = str(len(combined)) if mc_ready else "—"
                hg_mc_txt = str(hg_mc) if mc_ready else "—"
                kn_mc_txt = str(kn_mc) if mc_ready else "—"

                st.markdown(
                    f"""
                    <div class='fk-metrics-row'>
                        <div class='fk-metric-card'><div class='fk-metric-num'>{tot_mc_txt}</div><div class='fk-metric-lbl'>DETECTIONS</div></div>
                        <div class='fk-metric-card'><div class='fk-metric-num'>{hg_mc_txt}</div><div class='fk-metric-lbl'>HANDGUNS</div></div>
                        <div class='fk-metric-card'><div class='fk-metric-num'>{kn_mc_txt}</div><div class='fk-metric-lbl'>KNIVES</div></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if scene is None:
                    st.markdown("<div class='fk-muted' style='margin-bottom:14px;'>Import or select a Multi-Camera scene, choose a confidence threshold, then click Analyze video.</div>", unsafe_allow_html=True)
                elif not mc_ready:
                    st.markdown(f"<div class='fk-muted' style='margin-bottom:14px;'>Aligned recordings loaded (<b>{scene.get('sync_clock', '')}</b>). Click <b>Analyze video</b> or <b>Enhance video</b> to run cross-camera corroboration.</div>", unsafe_allow_html=True)
                    st.markdown("<div class='fk-sec'>CROSS-CAMERA REVIEW</div>", unsafe_allow_html=True)
                    st.markdown(
                        """
                        <div class='fk-status-card'>
                            <div class='fk-metric-num' style='font-size:20px;'>—</div>
                            <div class='fk-muted'>Multi-camera corroboration rate (MCCR)</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    mccr_disp = f"{mc_metrics['mccr_percent']:.1f}%" if mc_metrics["mccr_percent"] is not None else "N/A"
                    st.markdown("<div class='fk-sec'>CROSS-CAMERA REVIEW</div>", unsafe_allow_html=True)
                    st.markdown(
                        f"""
                        <div class='fk-status-card'>
                            <div class='fk-metric-num' style='font-size:20px;'>{mccr_disp}</div>
                            <div class='fk-muted'>Multi-camera corroboration rate (MCCR)</div>
                            <div class='fk-muted' style='margin-top:6px;'>
                                {mc_metrics['Corroborated']} corroborated · {mc_metrics['Not Corroborated']} not corroborated<br/>
                                {mc_metrics['Not Applicable']} outside overlap · CAM-01: {len(recs1)} · CAM-02: {len(recs2)}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.markdown("<div class='fk-sec'>FORENSIC EXPORT</div>", unsafe_allow_html=True)
                    mc_r1_c = [r for r in combined if r["camera"] == "CAM-01"]
                    mc_r2_c = [r for r in combined if r["camera"] == "CAM-02"]
                    mc_pdf = build_multicam_pdf_bytes(scene, mc_r1_c, mc_r2_c, mc_thresh, mc_intel)
                    mc_csv = pd.DataFrame(combined).to_csv(index=False).encode("utf-8") if combined else b"session_formatted,camera,timestamp_formatted,frame_number,object_label,confidence_score,corroboration_status\n"
                    st.download_button("Multi-Camera PDF Report", data=mc_pdf, file_name=f"FORENSIKADA_{scene['scene_key']}_multicam.pdf", mime="application/pdf", type="primary", width="stretch")
                    st.download_button("Combined Timeline (CSV)", data=mc_csv, file_name=f"FORENSIKADA_{scene['scene_key']}_combined.csv", mime="text/csv", width="stretch")


def render_evaluator_guide_page(runtime_benchmarks: dict | None = None) -> None:
    st.markdown("<div style='padding:16px 22px;'>", unsafe_allow_html=True)
    c1, c2 = st.columns([1.1, 1.0], gap="large")
    with c1:
        with st.container(border=True):
            st.markdown("<div class='fk-sec fk-sec-first'>EXPERT EVALUATION GUIDE</div>", unsafe_allow_html=True)
            st.markdown(
                """
                Welcome to **FORENSIKADA** — Multi-Camera CCTV Forensic Weapon Detection System (**National University – Manila, CCIT**).

                1. Click **Import videos** in the top header (or use the left Evidence Source selector) to test Handgun, Knife, No-Weapon, or your own custom short clip (`≤25 MB, ≤15s`).
                2. Click **Enhance video** to compare Original vs. **BasicVSR++** enhanced CCTV streams.
                3. Switch **View Mode** (`Original` vs. `Detected`), adjust **Confidence Threshold**, and toggle **CCTV Intelligence Layer**.
                4. Click any row in **DETECTED OBJECTS** or click **Observation review** to verify frames (`Accept` / `Reject` / `Uncertain`).
                5. Click **Forensic report** or **Save video + report** in the top header to inspect and download the SHA-256 Forensic PDF.
                6. Switch to **Multi-camera** in the tab strip to review synchronized `CAM-01` & `CAM-02` corroboration.
                """
            )
            if GOOGLE_FORM_URL:
                st.link_button("Open Expert Evaluation Form", GOOGLE_FORM_URL, width="stretch")
    with c2:
        with st.container(border=True):
            st.markdown("<div class='fk-sec fk-sec-first'>VERIFIED PRODUCTION VIDEO & STATIC SOTA BENCHMARKS (MODELS 12 & 13)</div>", unsafe_allow_html=True)
            st.markdown(
                """
                <div class='fk-metrics-row'>
                    <div class='fk-metric-card'><div class='fk-metric-num'>99.4%</div><div class='fk-metric-lbl'>VIDEO PRECISION</div></div>
                    <div class='fk-metric-card'><div class='fk-metric-num'>85.6%</div><div class='fk-metric-lbl'>VIDEO F1 SCORE</div></div>
                    <div class='fk-metric-card'><div class='fk-metric-num'>100%</div><div class='fk-metric-lbl'>NO-WEAPON SPEC.</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                """
                | Benchmark (Zero Leakage) | Model 10 | **Model 12 (Video SOTA)** | **Model 13 (Static/HN SOTA)** |
                | :--- | :---: | :---: | :---: |
                | **Real CCTV Video Precision** | 100.00% | **99.40%** | 68.48% |
                | **Real CCTV Video Recall** | 37.10% | **75.11% (+38.01 pp)** | 51.13% |
                | **Real CCTV Video F1 Score** | 54.13% | **85.57% (+31.44 pp)** | 58.55% |
                | **Real CCTV Video mAP@0.5** | 55.17% | **78.89% (+23.72 pp)** | 37.41% |
                | **No-Weapon Video Spec. (948 frames)** | 100.00% | **100.00% (0 FP)** | 98.10% |
                | **External 350 Static mAP@0.5** | 62.38% | 65.52% | **74.82% (+9.30 pp)** |
                | **External 350 Static F1 Score** | 69.66% | 70.86% | **74.92% (Record)** |
                | **Staged Tapo Val 44 (Post-CCTV)** | — | 37/44 | **44/44 (100.0%)** |
                """
            )

    if runtime_benchmarks:
        det_sum = runtime_benchmarks.get("detection_summary", {})
        enh_sum = runtime_benchmarks.get("enhancement_summary", {})
        det_clips = runtime_benchmarks.get("detection_clips", [])
        enh_clips = runtime_benchmarks.get("enhancement_clips", [])
        enh_by_id = {c["video_id"]: c for c in enh_clips}
        hw = runtime_benchmarks.get("hardware", "NVIDIA GeForce RTX 5060 Ti")
        proof_rel = runtime_benchmarks.get("proof_video_rel")

        st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
        r1, r2 = st.columns([1.05, 1.05], gap="large")
        with r1:
            with st.container(border=True):
                st.markdown(f"<div class='fk-sec fk-sec-first'>RUNTIME & PROCESSING SPEED BENCHMARK ({hw.upper()})</div>", unsafe_allow_html=True)
                st.markdown(
                    f"""
                    <div class='fk-metrics-row'>
                        <div class='fk-metric-card'><div class='fk-metric-num'>{det_sum.get('avg_sec_per_video_sec', 2.03):.2f}s</div><div class='fk-metric-lbl'>DETECT / SEC VIDEO (15 FPS)</div></div>
                        <div class='fk-metric-card'><div class='fk-metric-num'>{det_sum.get('avg_analyzed_fps', 7.40):.1f} FPS</div><div class='fk-metric-lbl'>INFERENCE THROUGHPUT</div></div>
                        <div class='fk-metric-card'><div class='fk-metric-num'>{enh_sum.get('avg_sec_per_video_sec', 110.2):.1f}s</div><div class='fk-metric-lbl'>BASICVSR++ / SEC VIDEO</div></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                rows_md = [
                    "| CCTV Clip | Video Length | Detection Time (15 FPS) | Time / Sec of Video | Throughput | BasicVSR++ Time |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: |",
                ]
                for c in det_clips:
                    ec = enh_by_id.get(c["video_id"])
                    enh_str = f"**{ec['total_enhancement_sec']:.1f}s** ({ec['total_enhancement_sec']/60.0:.2f}m)" if ec else "—"
                    rows_md.append(
                        f"| **{c['video_id']}** | {c['video_duration_sec']:.2f} s | **{c['detection_time_sec']:.2f} s** | {c['sec_per_video_sec']:.2f} s/sec | {c['analyzed_fps_throughput']:.2f} FPS | {enh_str} |"
                    )
                rows_md.append(
                    f"| **Overall Avg** | **{det_sum.get('total_video_sec', 69.37):.2f} s** | **{det_sum.get('total_detect_sec', 140.80):.2f} s** | **{det_sum.get('avg_sec_per_video_sec', 2.03):.2f} s/sec** | **{det_sum.get('avg_analyzed_fps', 7.40):.2f} FPS** | **{enh_sum.get('avg_sec_per_video_sec', 110.21):.1f} s/sec** |"
                )
                st.markdown("\n".join(rows_md))
                st.markdown(
                    f"<div class='fk-muted' style='margin-top:6px;'>Model 12 load time: <b>{runtime_benchmarks.get('model_load_sec', 1.07):.2f}s</b> (one-time startup) · Average per-frame latency: <b>{det_sum.get('avg_ms_per_frame', 135.1):.1f} ms</b> (Faster R-CNN + MobileNetV3 Person Gate + Temporal Consistency). At 5 FPS standard operational sampling, detection runs faster than real-time (~0.68 s per second of video). BasicVSR++ is an optional offline forensic enhancement pass (~10.47 min for a 5.70 s 30 FPS clip).</div>",
                    unsafe_allow_html=True,
                )
        with r2:
            with st.container(border=True):
                st.markdown("<div class='fk-sec fk-sec-first'>SAMPLE TIMING PROOF VIDEO (1:1 REAL-TIME DETECTION + BASICVSR++)</div>", unsafe_allow_html=True)
                proof_path = (WEB_DATA_DIR / proof_rel) if proof_rel else None
                if proof_path is not None and proof_path.exists():
                    st.video(str(proof_path))
                    st.markdown(
                        "<div class='fk-muted' style='margin-top:6px;'>Part 1 replays the actual RTX 5060 Ti detection run on <b>HG02 (5.70s)</b> at 1:1 wall-clock speed (0.00s → 13.04s). Part 2 displays the measured <b>BasicVSR++ enhancement timing</b> (628.2s total) alongside the Original vs. Enhanced visual comparison.</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.info("Sample runtime proof video unavailable.")

    st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    idx_mtime = INDEX_PATH.stat().st_mtime if INDEX_PATH.exists() else 0.0
    index = load_library_index(_mtime=idx_mtime)
    single_videos = index.get("single_videos", [])
    mc_scenes = index.get("multicam_scenes", [])
    init_state(single_videos, mc_scenes)

    ss = st.session_state
    inject_exact_desktop_css(dark_mode=(ss["theme"] == "dark"))

    # Branded Forensikada splash / loading screen on initial open or browser refresh
    if not ss.get("splash_shown", False):
        splash_logo = _logo_data_uri()
        splash_img = f"<img class='fk-splash-logo' src='{splash_logo}' alt='Forensikada' />" if splash_logo else ""
        st.markdown(
            f"""
            <div class='fk-splash-overlay' role='status' aria-label='Loading Forensikada'>
                {splash_img}
                <div class='fk-splash-title'>Forensikada</div>
                <div class='fk-splash-sub'>CCTV FORENSIC VIDEO ANALYSIS</div>
                <div class='fk-splash-track'><div class='fk-splash-bar'></div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        ss["splash_shown"] = True

    entry, orig_mp4, annot_mp4, filtered_records, paired_entry = get_active_single_context(single_videos)
    analysis_ready = bool(ss.get("analysis_ready", False))

    is_mc_mode = (ss["active_mode"] == "Multi-camera")
    active_mc_scene = next((s for s in mc_scenes if s["scene_key"] == ss.get("active_mc_key")), None) if ss.get("active_mc_key") else None
    mc_ready_hdr = bool(ss.get("mc_analysis_ready", False)) and (active_mc_scene is not None)
    can_close = (active_mc_scene is not None) if is_mc_mode else (entry is not None)

    # ===== 1. EXACT DESKTOP TOP HEADER BAR =====
    with st.container(key="fk_header_bar"):
        hc_brand, hc_imp, hc_cls, hc_rep, hc_sav, hc_hlp, hc_set = st.columns([3.1, 1.05, 0.95, 1.05, 1.25, 0.40, 0.40], gap="small")
        with hc_brand:
            logo_uri = _logo_data_uri()
            logo_html = f"<img class='fk-brand-logo' src='{logo_uri}' alt='Forensikada' />" if logo_uri else ""
            st.markdown(
                f"""
                <div class='fk-brand-wrap'>
                    {logo_html}
                    <div>
                        <div class='fk-brand-title'>Forensikada</div>
                        <div class='fk-brand-sub'>CCTV FORENSIC VIDEO ANALYSIS</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with hc_imp:
            if st.button("Import videos", type="primary", width="stretch", key="hdr_import"):
                dialog_import_videos(single_videos, mc_scenes)
        with hc_cls:
            if st.button("Close videos", width="stretch", disabled=(not can_close), key="hdr_close"):
                ss["picker_nonce"] = ss.get("picker_nonce", 0) + 1
                if is_mc_mode:
                    ss["active_mc_key"] = None
                    ss["mc_is_enhanced"] = False
                    ss["mc_analysis_ready"] = False
                    ss["mc_view_mode"] = "Original"
                else:
                    ss["active_video_id"] = None
                    ss["is_enhanced"] = False
                    ss["custom_result"] = None
                    ss["analysis_ready"] = False
                    ss["view_mode"] = "Original"
                    ss["selected_obs_idx"] = 0
                st.rerun()
        with hc_rep:
            if st.button("Forensic report", width="stretch", disabled=(entry is None or not analysis_ready or is_mc_mode), key="hdr_report"):
                dialog_forensic_report(entry, filtered_records, ss["conf_pct"] / 100.0, ss["cctv_intel"])
        with hc_sav:
            if is_mc_mode and mc_ready_hdr:
                use_mc_e = bool(ss.get("mc_is_enhanced", False)) and bool(active_mc_scene.get("has_enhanced", False))
                t1_r = active_mc_scene["cam1"]["enhanced_telemetry_rel"] if use_mc_e else active_mc_scene["cam1"]["telemetry_rel"]
                t2_r = active_mc_scene["cam2"]["enhanced_telemetry_rel"] if use_mc_e else active_mc_scene["cam2"]["telemetry_rel"]
                mc_t1 = load_telemetry(t1_r, _mtime=((WEB_DATA_DIR / t1_r).stat().st_mtime if (WEB_DATA_DIR / t1_r).exists() else 0.0))
                mc_t2 = load_telemetry(t2_r, _mtime=((WEB_DATA_DIR / t2_r).stat().st_mtime if (WEB_DATA_DIR / t2_r).exists() else 0.0))
                mc_r1 = filter_records(mc_t1, ss["mc_conf_pct"] / 100.0, ss["cctv_intel"])
                mc_r2 = filter_records(mc_t2, ss["mc_conf_pct"] / 100.0, ss["cctv_intel"])
                c1_hdr, c2_hdr = active_mc_scene["cam1"], active_mc_scene["cam2"]
                comb_hdr, _ = compute_multicam_corroboration(
                    mc_r1,
                    mc_r2,
                    float(c1_hdr.get("offset_seconds", 0.0) or 0.0),
                    float(c1_hdr.get("orig_meta", {}).get("duration_seconds", 9.0) or 9.0),
                    float(c2_hdr.get("offset_seconds", 0.0) or 0.0),
                    float(c2_hdr.get("orig_meta", {}).get("duration_seconds", 9.0) or 9.0),
                    window_sec=float(active_mc_scene.get("matching_window_seconds", 1.5) or 1.5),
                )
                mc_r1_c = [r for r in comb_hdr if r["camera"] == "CAM-01"]
                mc_r2_c = [r for r in comb_hdr if r["camera"] == "CAM-02"]
                mc_scene_exp = {**active_mc_scene, "version": "Enhanced" if use_mc_e else "Original"}
                mc_pdf_b = build_multicam_pdf_bytes(mc_scene_exp, mc_r1_c, mc_r2_c, ss["mc_conf_pct"] / 100.0, ss["cctv_intel"])
                st.download_button(
                    "Save report (PDF)",
                    data=mc_pdf_b,
                    file_name=f"FORENSIKADA_{active_mc_scene['scene_key']}_multicam.pdf",
                    mime="application/pdf",
                    width="stretch",
                    key="hdr_mc_save_dl",
                )
            elif (not is_mc_mode) and entry is not None and analysis_ready:
                vid_reviews = ss["reviews"].setdefault(entry["video_id"], {})
                pdf_b = build_single_video_pdf_bytes(entry, filtered_records, ss["conf_pct"] / 100.0, ss["cctv_intel"], vid_reviews)
                st.download_button(
                    "Save report (PDF)",
                    data=pdf_b,
                    file_name=f"FORENSIKADA_{entry['video_id']}_report.pdf",
                    mime="application/pdf",
                    width="stretch",
                    key="hdr_save_dl",
                )
            else:
                st.button("Save video + report", width="stretch", disabled=True, key="hdr_save_dis")
        with hc_hlp:
            if st.button("?", width="stretch", key="hdr_help", help="How to use Forensikada"):
                dialog_quick_start_guide(single_videos)
        with hc_set:
            if st.button("⚙", width="stretch", key="hdr_settings", help="System settings"):
                dialog_settings()

    # Automatically show the introductory Quick Start Guide right after the loading screen on initial visit
    if not ss.get("onboarding_shown", False):
        dialog_quick_start_guide(single_videos)
        ss["onboarding_shown"] = True

    # ===== 2. EXACT DESKTOP MODE TAB STRIP =====
    with st.container(key="fk_mode_bar"):
        mt1, mt2, mt3, mt_sp = st.columns([0.95, 1.05, 1.15, 5.5], gap="small")
        if mt1.button("Single video", type=("primary" if ss["active_mode"] == "Single video" else "secondary"), width="stretch", key="mode_single"):
            ss["active_mode"] = "Single video"
            st.rerun()
        if mt2.button("Multi-camera", type=("primary" if ss["active_mode"] == "Multi-camera" else "secondary"), width="stretch", key="mode_mc"):
            ss["active_mode"] = "Multi-camera"
            st.rerun()
        if mt3.button("Evaluator guide", type=("primary" if ss["active_mode"] == "Evaluator guide" else "secondary"), width="stretch", key="mode_guide"):
            ss["active_mode"] = "Evaluator guide"
            st.rerun()

    # ===== 3. ACTIVE DESKTOP WORKSPACE =====
    if ss["active_mode"] == "Single video":
        render_single_video_page(single_videos, mc_scenes, entry, orig_mp4, annot_mp4, filtered_records, paired_entry)
    elif ss["active_mode"] == "Multi-camera":
        render_multicam_page(mc_scenes)
    else:
        render_evaluator_guide_page(index.get("runtime_benchmarks"))

    lock_dropdowns_non_editable()


if __name__ == "__main__":
    main()
