import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import streamlit as st
from openai import OpenAIError

from app.ingestion import PROJECT_ROOT, parse_college_overview
from app.multimodal import (
    STREAMLIT_FILE_TYPES,
    describe_ocr_status,
    extract_text_from_bytes,
    read_uploaded_file_bytes,
    sanitize_filename,
    save_uploaded_to_knowledge_base,
    transcribe_audio_bytes,
)
from app.scheduler import (
    get_sync_status,
    run_sync_once,
    start_periodic_website_sync,
    stop_periodic_website_sync,
)
from app.rag import (
    EvidenceChunk,
    SQLiteVectorStore,
    build_vector_store,
    create_chat_model,
    describe_active_provider,
    describe_dense_embedding_status,
    prepare_answer_stream,
)
from app.voice import DEFAULT_EN_VOICE, DEFAULT_TE_VOICE, synthesize_speech
from app.web_search import (
    DEFAULT_COLLEGE_WEBSITE_URL,
    clear_website_cache,
    fetch_live_website_context,
    get_website_cache_status,
    sync_website_to_knowledge_base,
)


STARTER_PROMPTS: list[tuple[str, str, str]] = [
    ("🎓", "Programs & Fees", "Compare all B.Tech, M.Tech, MBA, and Diploma programs with intake and annual fees."),
    ("🧮", "Total Seat Intake", "What is the total seat intake for B.Tech, M.Tech, MBA, Diploma, and overall?"),
    ("👨‍🏫", "All HODs Directory", "List all HODs with their department, qualification, email, and phone extension."),
    ("🏛️", "Principal & Director", "Tell me about SVEC's Principal and Technical Director with their contact details."),
    ("🏆", "Accreditations & Stats", "Summarize SVEC's accreditations, Silver Jubilee milestone, placements, and key stats."),
    ("👥", "Educational Society", "List all Sri Vasavi Educational Society office bearers and members."),
    ("🔬", "Research & Patents", "Which HODs hold patent grants, Ph.D. guideships, or notable research metrics?"),
    ("📍", "Contact & Quick Links", "What is SVEC's address, phone numbers, email, and student portal quick links?"),
]

KPI_ICONS = ["🎓", "🪑", "💼", "👨‍🏫", "🌳"]

_AVATAR_GRADIENTS = [
    "linear-gradient(135deg, #2563eb, #06b6d4)",
    "linear-gradient(135deg, #d97706, #f59e0b)",
    "linear-gradient(135deg, #4f46e5, #818cf8)",
    "linear-gradient(135deg, #0d9488, #2dd4bf)",
    "linear-gradient(135deg, #0284c7, #38bdf8)",
    "linear-gradient(135deg, #7c3aed, #a78bfa)",
]

THEME_TOKENS: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#060b16",
        "bg_mesh": (
            "radial-gradient(ellipse 70% 50% at 10% -5%, rgba(37, 99, 235, 0.24), transparent 62%), "
            "radial-gradient(ellipse 55% 45% at 92% 8%, rgba(245, 158, 11, 0.12), transparent 60%), "
            "radial-gradient(ellipse 60% 50% at 50% 100%, rgba(6, 182, 212, 0.12), transparent 64%)"
        ),
        "grid_dot": "rgba(148, 163, 184, 0.08)",
        "header_bg": "rgba(6, 11, 22, 0.88)",
        "sidebar_bg": "#0b1222",
        "sidebar_border": "rgba(148, 163, 184, 0.16)",
        "bottom_bg": "rgba(6, 11, 22, 0.92)",
        "text_primary": "#f1f5f9",
        "text_secondary": "#cbd5e1",
        "text_muted": "#94a3b8",
        "card_bg": "#111b30",
        "card_bg_grad": "linear-gradient(160deg, #16233d 0%, #0e1729 100%)",
        "card_border": "rgba(148, 163, 184, 0.22)",
        "card_lip": "rgba(59, 130, 246, 0.48)",
        "card_highlight": "rgba(255, 255, 255, 0.09)",
        "card_shadow": "0 16px 34px -12px rgba(0, 0, 0, 0.70), 0 4px 12px -4px rgba(0, 0, 0, 0.45)",
        "card_hover_shadow": "0 22px 42px -12px rgba(37, 99, 235, 0.36), 0 10px 20px -6px rgba(0, 0, 0, 0.6)",
        "btn_bg_solid": "#162238",
        "btn_bg_grad": "linear-gradient(180deg, #1d2d4a 0%, #131e33 100%)",
        "btn_hover_solid": "#1e3a6e",
        "btn_hover_grad": "linear-gradient(180deg, #244785 0%, #1a3363 100%)",
        "btn_border": "rgba(96, 165, 250, 0.30)",
        "btn_lip": "#2563eb",
        "btn_text": "#f8fafc",
        "btn_shadow": "0 8px 18px -6px rgba(0, 0, 0, 0.65), inset 0 1px 0 rgba(255, 255, 255, 0.12)",
        "disabled_bg": "#101827",
        "disabled_text": "#64748b",
        "input_bg": "#0f1a2e",
        "input_text": "#f1f5f9",
        "input_border": "rgba(96, 165, 250, 0.32)",
        "menu_bg": "#111b30",
        "menu_hover": "#1e3a6e",
        "chat_user_bg": "linear-gradient(145deg, #172b52 0%, #101b32 100%)",
        "chat_bot_bg": "linear-gradient(160deg, #131e34 0%, #0d1626 100%)",
        "pill_bg": "rgba(148, 163, 184, 0.14)",
        "pill_border": "rgba(148, 163, 184, 0.28)",
        "pill_full_bg": "rgba(16, 185, 129, 0.18)",
        "pill_full_border": "rgba(52, 211, 153, 0.48)",
        "pill_full_text": "#6ee7b7",
        "pill_rag_bg": "rgba(59, 130, 246, 0.22)",
        "pill_rag_border": "rgba(96, 165, 250, 0.48)",
        "pill_rag_text": "#93c5fd",
        "role_dept_bg": "rgba(59, 130, 246, 0.22)",
        "role_dept_text": "#93c5fd",
        "role_admin_bg": "rgba(245, 158, 11, 0.22)",
        "role_admin_text": "#fcd34d",
        "hero_bg": "linear-gradient(132deg, #0b1f47 0%, #163b7a 52%, #1d4ed8 100%)",
        "hero_shadow": "0 24px 52px -18px rgba(37, 99, 235, 0.38), 0 16px 30px -12px rgba(0, 0, 0, 0.72), inset 0 1px 0 rgba(255, 255, 255, 0.20)",
        "hero_lip": "rgba(96, 165, 250, 0.58)",
        "kpi_value_grad": "linear-gradient(135deg, #f8fafc 0%, #93c5fd 60%, #fde68a 100%)",
        "divider": "rgba(148, 163, 184, 0.18)",
        "expander_bg": "#101a2e",
        "nav_bg": "#0e172a",
        "nav_item_bg": "#142038",
        "nav_item_text": "#e2e8f0",
        "nav_active": "linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%)",
        "nav_active_text": "#ffffff",
        "metric_bg": "#111b30",
        "code_bg": "#1b2944",
        "code_text": "#93c5fd",
        "brand_chip_bg": "#13213d",
        "brand_chip_border": "rgba(96, 165, 250, 0.36)",
        "attach_bg": "rgba(37, 99, 235, 0.20)",
        "attach_border": "rgba(96, 165, 250, 0.42)",
        "attach_text": "#bfdbfe",
    },
    "light": {
        "bg": "#eef3fb",
        "bg_mesh": (
            "radial-gradient(ellipse 72% 52% at 6% -4%, rgba(37, 99, 235, 0.13), transparent 58%), "
            "radial-gradient(ellipse 55% 42% at 94% 8%, rgba(217, 119, 6, 0.10), transparent 56%), "
            "radial-gradient(ellipse 65% 48% at 50% 100%, rgba(14, 165, 233, 0.09), transparent 62%)"
        ),
        "grid_dot": "rgba(15, 42, 86, 0.07)",
        "header_bg": "rgba(238, 243, 251, 0.88)",
        "sidebar_bg": "#ffffff",
        "sidebar_border": "rgba(15, 42, 86, 0.12)",
        "bottom_bg": "rgba(238, 243, 251, 0.92)",
        "text_primary": "#0f172a",
        "text_secondary": "#334155",
        "text_muted": "#475569",
        "card_bg": "#ffffff",
        "card_bg_grad": "linear-gradient(160deg, #ffffff 0%, #f4f8ff 100%)",
        "card_border": "rgba(15, 42, 86, 0.13)",
        "card_lip": "rgba(29, 78, 216, 0.28)",
        "card_highlight": "rgba(255, 255, 255, 1)",
        "card_shadow": "0 14px 30px -12px rgba(15, 42, 86, 0.15), 0 4px 10px -2px rgba(15, 42, 86, 0.06)",
        "card_hover_shadow": "0 22px 40px -12px rgba(37, 99, 235, 0.22), 0 8px 18px -4px rgba(15, 42, 86, 0.12)",
        "btn_bg_solid": "#ffffff",
        "btn_bg_grad": "linear-gradient(180deg, #ffffff 0%, #f1f6ff 100%)",
        "btn_hover_solid": "#e0ecff",
        "btn_hover_grad": "linear-gradient(180deg, #eff6ff 0%, #dbeafe 100%)",
        "btn_border": "rgba(29, 78, 216, 0.22)",
        "btn_lip": "rgba(29, 78, 216, 0.34)",
        "btn_text": "#0f172a",
        "btn_shadow": "0 8px 16px -8px rgba(15, 42, 86, 0.18), inset 0 1px 0 #ffffff",
        "disabled_bg": "#f1f5f9",
        "disabled_text": "#94a3b8",
        "input_bg": "#ffffff",
        "input_text": "#0f172a",
        "input_border": "rgba(29, 78, 216, 0.26)",
        "menu_bg": "#ffffff",
        "menu_hover": "#e0ecff",
        "chat_user_bg": "linear-gradient(145deg, #e0edff 0%, #eff6ff 100%)",
        "chat_bot_bg": "linear-gradient(160deg, #ffffff 0%, #f7faff 100%)",
        "pill_bg": "rgba(15, 42, 86, 0.06)",
        "pill_border": "rgba(15, 42, 86, 0.16)",
        "pill_full_bg": "rgba(16, 185, 129, 0.12)",
        "pill_full_border": "rgba(5, 150, 105, 0.34)",
        "pill_full_text": "#047857",
        "pill_rag_bg": "rgba(37, 99, 235, 0.10)",
        "pill_rag_border": "rgba(37, 99, 235, 0.32)",
        "pill_rag_text": "#1d4ed8",
        "role_dept_bg": "rgba(37, 99, 235, 0.11)",
        "role_dept_text": "#1d4ed8",
        "role_admin_bg": "rgba(217, 119, 6, 0.13)",
        "role_admin_text": "#b45309",
        "hero_bg": "linear-gradient(132deg, #0f2a56 0%, #1d4e89 52%, #2563eb 100%)",
        "hero_shadow": "0 24px 48px -18px rgba(15, 42, 86, 0.36), 0 12px 24px -10px rgba(37, 99, 235, 0.24), inset 0 1px 0 rgba(255, 255, 255, 0.26)",
        "hero_lip": "rgba(15, 42, 86, 0.48)",
        "kpi_value_grad": "linear-gradient(135deg, #0f2a56 0%, #1d4ed8 65%, #b45309 100%)",
        "divider": "rgba(15, 42, 86, 0.12)",
        "expander_bg": "#ffffff",
        "nav_bg": "#e4ecf9",
        "nav_item_bg": "#ffffff",
        "nav_item_text": "#1e293b",
        "nav_active": "linear-gradient(135deg, #1d4ed8 0%, #2563eb 100%)",
        "nav_active_text": "#ffffff",
        "metric_bg": "#ffffff",
        "code_bg": "#e0ecff",
        "code_text": "#1e40af",
        "brand_chip_bg": "#eff5ff",
        "brand_chip_border": "rgba(29, 78, 216, 0.24)",
        "attach_bg": "#eff6ff",
        "attach_border": "rgba(37, 99, 235, 0.32)",
        "attach_text": "#1e40af",
    },
}


def build_theme_css(mode: str) -> str:
    t = THEME_TOKENS["light" if mode == "light" else "dark"]
    return f"""
<style>
    /* ===== Ambient Studio Spatial Canvas (clean fixed background-size) ===== */
    html, body, .stApp, [data-testid="stAppViewContainer"] {{
        background-color: {t['bg']} !important;
        background-image: {t['bg_mesh']}, radial-gradient({t['grid_dot']} 1px, transparent 1px) !important;
        background-size: 100% 100%, 100% 100%, 100% 100%, 26px 26px !important;
        background-repeat: no-repeat, no-repeat, no-repeat, repeat !important;
        background-attachment: fixed !important;
        color: {t['text_primary']} !important;
    }}

    [data-testid="stHeader"] {{
        background-color: {t['header_bg']} !important;
        backdrop-filter: blur(16px) !important;
        -webkit-backdrop-filter: blur(16px) !important;
        border-bottom: 1px solid {t['divider']} !important;
    }}
    [data-testid="stHeader"] button,
    [data-testid="stHeader"] span,
    [data-testid="stHeader"] svg {{
        color: {t['text_primary']} !important;
        fill: currentColor !important;
    }}

    [data-testid="stBottom"],
    [data-testid="stBottomBlockContainer"] {{
        background-color: {t['bottom_bg']} !important;
        backdrop-filter: blur(18px) !important;
        -webkit-backdrop-filter: blur(18px) !important;
        border-top: 1px solid {t['divider']} !important;
    }}

    /* ===== Main Container Clearance ===== */
    .block-container,
    [data-testid="stMainBlockContainer"] {{
        padding-top: 4.35rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1200px !important;
    }}

    /* ===== Typography ===== */
    [data-testid="stAppViewContainer"] p,
    [data-testid="stAppViewContainer"] li,
    [data-testid="stAppViewContainer"] label,
    [data-testid="stAppViewContainer"] h1,
    [data-testid="stAppViewContainer"] h2,
    [data-testid="stAppViewContainer"] h3,
    [data-testid="stAppViewContainer"] h4,
    [data-testid="stAppViewContainer"] h5 {{
        color: {t['text_primary']};
    }}
    [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"],
    [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] p {{
        color: {t['text_muted']} !important;
    }}
    [data-testid="stAppViewContainer"] code {{
        background-color: {t['code_bg']} !important;
        color: {t['code_text']} !important;
        border-radius: 6px;
        padding: 0.1rem 0.38rem;
        border: 1px solid {t['card_border']};
    }}
    hr {{
        border-color: {t['divider']} !important;
    }}

    /* ===== Frosted 3D Sidebar ===== */
    [data-testid="stSidebar"],
    [data-testid="stSidebarContent"],
    [data-testid="stSidebar"] > div {{
        background-color: {t['sidebar_bg']} !important;
        color: {t['text_primary']} !important;
    }}
    [data-testid="stSidebar"] {{
        border-right: 1px solid {t['sidebar_border']} !important;
    }}
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4 {{
        color: {t['text_primary']} !important;
    }}

    /* ===== Sleek Minimal Sidebar Header & Collapse/Expand Button ===== */
    [data-testid="stSidebarHeader"] {{
        padding: 0.7rem 0.9rem 0.25rem 0.9rem !important;
        min-height: 2.6rem !important;
        margin-bottom: -0.35rem !important;
        display: flex !important;
        align-items: center !important;
        justify-content: space-between !important;
    }}
    [data-testid="stSidebarHeader"]::before {{
        content: "🎓  SVEC MENU";
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.1em;
        color: {t['text_muted']};
        padding-left: 0.2rem;
    }}
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stSidebarHeader"] button,
    [data-testid="stExpandSidebarButton"] button,
    [data-testid="collapsedControl"] button {{
        background: transparent !important;
        background-color: transparent !important;
        background-image: none !important;
        border: 1px solid transparent !important;
        border-bottom: 1px solid transparent !important;
        border-radius: 10px !important;
        box-shadow: none !important;
        min-height: 32px !important;
        height: 32px !important;
        width: 32px !important;
        padding: 0 !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        color: {t['text_muted']} !important;
        transform: none !important;
        transition: background-color 0.16s ease, color 0.16s ease, border-color 0.16s ease !important;
    }}
    [data-testid="stSidebarCollapseButton"] button:hover,
    [data-testid="stSidebarHeader"] button:hover,
    [data-testid="stExpandSidebarButton"] button:hover,
    [data-testid="collapsedControl"] button:hover {{
        background-color: {t['brand_chip_bg']} !important;
        background-image: none !important;
        border-color: {t['brand_chip_border']} !important;
        color: {t['text_primary']} !important;
        box-shadow: none !important;
        transform: none !important;
    }}
    [data-testid="stSidebarCollapseButton"] button svg,
    [data-testid="stSidebarHeader"] button svg,
    [data-testid="stExpandSidebarButton"] button svg,
    [data-testid="collapsedControl"] button svg {{
        width: 18px !important;
        height: 18px !important;
        fill: currentColor !important;
        color: currentColor !important;
    }}

    /* Clean thin scrollbar inside sidebar */
    [data-testid="stSidebarContent"]::-webkit-scrollbar {{
        width: 6px;
    }}
    [data-testid="stSidebarContent"]::-webkit-scrollbar-thumb {{
        background: {t['divider']};
        border-radius: 999px;
    }}

    .svec-sidebar-brand {{
        background: {t['brand_chip_bg']};
        border: 1px solid {t['brand_chip_border']};
        border-radius: 14px;
        padding: 0.85rem 0.95rem;
        margin-top: 0.15rem;
        margin-bottom: 0.85rem;
        box-shadow: inset 0 1px 0 {t['card_highlight']}, 0 10px 22px -12px rgba(37, 99, 235, 0.30);
    }}
    .svec-sidebar-brand-title {{
        font-size: 1.04rem;
        font-weight: 800;
        color: {t['text_primary']};
    }}
    .svec-sidebar-brand-sub {{
        font-size: 0.78rem;
        color: {t['text_muted']};
        margin-top: 0.25rem;
        line-height: 1.5;
    }}

    /* ===== Sleek 3D Hero Stage (clean, NO globe) ===== */
    .svec-hero-stage {{
        perspective: 1400px;
        margin-bottom: 1rem;
    }}
    .svec-hero {{
        position: relative;
        overflow: hidden;
        background: {t['hero_bg']};
        border-radius: 22px;
        padding: 1.65rem 2rem;
        border: 1px solid rgba(255, 255, 255, 0.22);
        border-bottom: 4px solid {t['hero_lip']};
        box-shadow: {t['hero_shadow']};
        transition: transform 0.28s ease, box-shadow 0.28s ease;
    }}
    .svec-hero:hover {{
        transform: translateY(-2px);
    }}
    .svec-hero::before {{
        content: "";
        position: absolute;
        inset: 0;
        background: linear-gradient(
            115deg,
            rgba(255, 255, 255, 0.14) 0%,
            rgba(255, 255, 255, 0.02) 40%,
            transparent 60%,
            rgba(253, 230, 138, 0.10) 100%
        );
        pointer-events: none;
    }}
    .svec-hero-badges {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-bottom: 0.7rem;
        position: relative;
        z-index: 2;
    }}
    .svec-badge {{
        display: inline-block;
        padding: 0.22rem 0.72rem;
        border-radius: 999px;
        font-size: 0.73rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        background: rgba(255, 255, 255, 0.16);
        color: #f8fafc !important;
        border: 1px solid rgba(255, 255, 255, 0.28);
    }}
    .svec-badge-gold {{
        background: rgba(245, 158, 11, 0.28);
        color: #fde68a !important;
        border-color: rgba(253, 230, 138, 0.55);
    }}
    .svec-hero h1 {{
        position: relative;
        z-index: 2;
        margin: 0 !important;
        font-size: 2rem !important;
        font-weight: 850 !important;
        letter-spacing: -0.025em !important;
        color: #ffffff !important;
        line-height: 1.18 !important;
    }}
    .svec-hero p {{
        position: relative;
        z-index: 2;
        margin: 0.5rem 0 0 0 !important;
        color: #e0edff !important;
        font-size: 0.96rem !important;
        line-height: 1.5 !important;
        max-width: 820px;
    }}
    .svec-hero-formats {{
        position: relative;
        z-index: 2;
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-top: 0.85rem;
    }}
    .svec-format-chip {{
        font-size: 0.7rem;
        font-weight: 600;
        padding: 0.16rem 0.58rem;
        border-radius: 8px;
        background: rgba(15, 23, 42, 0.28);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #dbeafe !important;
    }}

    /* ===== 3D Floating KPI Cubes ===== */
    .svec-kpi-card {{
        background-color: {t['card_bg']};
        background-image: {t['card_bg_grad']};
        border: 1px solid {t['card_border']};
        border-bottom: 3px solid {t['card_lip']};
        border-radius: 16px;
        padding: 0.9rem 0.75rem 0.85rem 0.75rem;
        text-align: center;
        box-shadow: {t['card_shadow']}, inset 0 1px 0 {t['card_highlight']};
        transition: transform 0.22s ease, box-shadow 0.22s ease;
    }}
    .svec-kpi-card:hover {{
        transform: translateY(-5px);
        box-shadow: {t['card_hover_shadow']}, inset 0 1px 0 {t['card_highlight']};
    }}
    .svec-kpi-icon {{
        font-size: 1.08rem;
        margin-bottom: 0.2rem;
    }}
    .svec-kpi-value {{
        font-size: 1.42rem;
        font-weight: 850;
        line-height: 1.15;
        background: {t['kpi_value_grad']};
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }}
    .svec-kpi-label {{
        font-size: 0.73rem;
        color: {t['text_muted']} !important;
        margin-top: 0.2rem;
        font-weight: 600;
    }}

    /* ===== BULLETPROOF Segmented Controls (Theme Toggle + Nav) ===== */
    [data-testid="stSegmentedControl"],
    [data-testid="stSegmentedControl"] > div,
    [data-testid="stSegmentedControl"] [role="radiogroup"],
    [data-testid="stButtonGroup"],
    [data-testid="stButtonGroup"] > div {{
        background-color: {t['nav_bg']} !important;
        border: 1px solid {t['card_border']} !important;
        border-radius: 13px !important;
        padding: 0.2rem !important;
        box-shadow: {t['card_shadow']} !important;
    }}
    [data-testid="stSegmentedControl"] button,
    [data-testid="stButtonGroup"] button {{
        background-color: {t['nav_item_bg']} !important;
        background-image: none !important;
        color: {t['nav_item_text']} !important;
        border: 1px solid transparent !important;
        border-radius: 9px !important;
        font-weight: 600 !important;
        transition: all 0.16s ease !important;
    }}
    [data-testid="stSegmentedControl"] button *,
    [data-testid="stButtonGroup"] button * {{
        color: {t['nav_item_text']} !important;
    }}
    [data-testid="stSegmentedControl"] button:hover,
    [data-testid="stButtonGroup"] button:hover {{
        background-color: {t['btn_hover_solid']} !important;
        color: {t['btn_text']} !important;
    }}
    [data-testid="stSegmentedControl"] button[aria-pressed="true"],
    [data-testid="stSegmentedControl"] button[aria-checked="true"],
    [data-testid="stButtonGroup"] button[aria-pressed="true"],
    [data-testid="stButtonGroup"] button[aria-checked="true"] {{
        background-color: #2563eb !important;
        background-image: {t['nav_active']} !important;
        color: {t['nav_active_text']} !important;
        box-shadow: 0 6px 16px -4px rgba(37, 99, 235, 0.55) !important;
    }}
    [data-testid="stSegmentedControl"] button[aria-pressed="true"] *,
    [data-testid="stSegmentedControl"] button[aria-checked="true"] *,
    [data-testid="stButtonGroup"] button[aria-pressed="true"] *,
    [data-testid="stButtonGroup"] button[aria-checked="true"] * {{
        color: {t['nav_active_text']} !important;
    }}

    /* ===== BULLETPROOF 3D Buttons (Starter Cards, Follow-ups, Sidebar) ===== */
    [data-testid="stButton"] button,
    [data-testid="stDownloadButton"] button,
    button[data-testid^="stBaseButton-secondary"],
    button[data-testid^="stBaseButton-"] {{
        background-color: {t['btn_bg_solid']} !important;
        background-image: {t['btn_bg_grad']} !important;
        color: {t['btn_text']} !important;
        border: 1px solid {t['btn_border']} !important;
        border-bottom: 3px solid {t['btn_lip']} !important;
        border-radius: 12px !important;
        box-shadow: {t['btn_shadow']} !important;
        white-space: normal !important;
        height: auto !important;
        min-height: 2.65rem !important;
        padding: 0.48rem 0.85rem !important;
        line-height: 1.3 !important;
        font-weight: 600 !important;
        transition: transform 0.16s ease, box-shadow 0.16s ease, background-color 0.16s ease !important;
    }}
    [data-testid="stButton"] button *,
    [data-testid="stDownloadButton"] button *,
    button[data-testid^="stBaseButton-secondary"] * {{
        color: {t['btn_text']} !important;
        white-space: normal !important;
        overflow-wrap: break-word !important;
    }}
    [data-testid="stButton"] button:hover,
    [data-testid="stDownloadButton"] button:hover,
    button[data-testid^="stBaseButton-secondary"]:hover {{
        background-color: {t['btn_hover_solid']} !important;
        background-image: {t['btn_hover_grad']} !important;
        transform: translateY(-2px) !important;
        box-shadow: {t['card_hover_shadow']} !important;
    }}
    [data-testid="stButton"] button:disabled,
    button[data-testid^="stBaseButton-secondary"]:disabled {{
        background-color: {t['disabled_bg']} !important;
        background-image: none !important;
        color: {t['disabled_text']} !important;
        border-color: {t['divider']} !important;
        border-bottom-color: {t['divider']} !important;
        box-shadow: none !important;
        transform: none !important;
    }}
    [data-testid="stButton"] button:disabled *,
    button[data-testid^="stBaseButton-secondary"]:disabled * {{
        color: {t['disabled_text']} !important;
    }}
    [data-testid="stButton"] button[kind="primary"],
    button[data-testid="stBaseButton-primary"] {{
        background-color: #2563eb !important;
        background-image: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%) !important;
        color: #ffffff !important;
        border-color: rgba(147, 197, 253, 0.5) !important;
        border-bottom: 3px solid #1e3a8a !important;
    }}
    [data-testid="stButton"] button[kind="primary"] *,
    button[data-testid="stBaseButton-primary"] * {{
        color: #ffffff !important;
    }}

    /* Keep Segmented Control active override higher specificity than generic button */
    [data-testid="stSegmentedControl"] button[aria-pressed="true"],
    [data-testid="stSegmentedControl"] button[aria-checked="true"] {{
        background-color: #2563eb !important;
        background-image: {t['nav_active']} !important;
        border: 1px solid rgba(147, 197, 253, 0.35) !important;
        border-bottom: 2px solid #1e3a8a !important;
        min-height: 2.2rem !important;
        box-shadow: 0 6px 14px -4px rgba(37, 99, 235, 0.55) !important;
    }}
    [data-testid="stSegmentedControl"] button {{
        min-height: 2.2rem !important;
        border: 1px solid transparent !important;
        box-shadow: none !important;
    }}

    /* Keep header/sidebar-toggle/chat icon buttons compact and sleek */
    [data-testid="stHeader"] button,
    [data-testid="stChatInput"] button {{
        background-image: none !important;
        box-shadow: none !important;
        border-bottom-width: 1px !important;
        min-height: auto !important;
    }}
    [data-testid="stHeader"] button {{
        background-color: transparent !important;
        border-color: transparent !important;
        padding: 0.28rem !important;
    }}
    [data-testid="stChatInput"] button {{
        background-color: {t['btn_bg_solid']} !important;
        color: {t['btn_text']} !important;
        border-color: {t['btn_border']} !important;
        padding: 0.32rem 0.5rem !important;
    }}
    [data-testid="stChatInput"] button svg {{
        fill: {t['btn_text']} !important;
        color: {t['btn_text']} !important;
    }}

    /* ===== BULLETPROOF Selectbox (Streamlit 1.69 React Aria + BaseWeb fallback) ===== */
    [data-testid="stSelectbox"] > div,
    [data-testid="stSelectbox"] [data-testid="stWidgetLabel"] {{
        background-color: transparent !important;
        border: none !important;
    }}
    [data-testid="stSelectbox"] > div > div,
    [data-testid="stSelectbox"] > div > div > div,
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div {{
        background-color: {t['input_bg']} !important;
        background-image: none !important;
        color: {t['input_text']} !important;
        border: 1px solid {t['input_border']} !important;
        border-radius: 11px !important;
        box-shadow: inset 0 1px 0 {t['card_highlight']} !important;
    }}
    /* Keep inner wrapper/input/icon clean inside the single outer border */
    [data-testid="stSelectbox"] > div > div > div > div,
    [data-testid="stSelectbox"] > div > div input,
    [data-testid="stSelectbox"] [role="combobox"],
    [data-testid="stSelectbox"] button,
    [data-testid="stSelectbox"] [data-testid="stSelectboxIcon"] {{
        background-color: transparent !important;
        background-image: none !important;
        border: none !important;
        box-shadow: none !important;
        color: {t['input_text']} !important;
        -webkit-text-fill-color: {t['input_text']} !important;
        fill: {t['input_text']} !important;
    }}
    [data-testid="stSelectbox"] > div > div > div {{
        border: none !important;
        box-shadow: none !important;
        background-color: transparent !important;
    }}
    [data-testid="stSelectbox"] input::placeholder {{
        color: {t['text_muted']} !important;
    }}
    [data-testid="stSelectbox"] svg {{
        color: {t['input_text']} !important;
        fill: {t['input_text']} !important;
        stroke: {t['input_text']} !important;
    }}
    [data-testid="stSelectbox"] > div > div:focus-within,
    [data-testid="stSelectbox"] > div > div:hover {{
        border-color: #3b82f6 !important;
    }}
    .stTextInput input,
    [data-testid="stTextInput"] input {{
        background-color: {t['input_bg']} !important;
        color: {t['input_text']} !important;
        border: 1px solid {t['input_border']} !important;
        border-radius: 11px !important;
    }}
    /* Dropdown popup menu (Streamlit 1.69 stSelectboxVirtualDropdown + BaseWeb portal) */
    [data-testid="stSelectboxVirtualDropdown"],
    [data-testid="stSelectboxVirtualDropdown"] > div,
    [data-baseweb="popover"],
    [data-baseweb="popover"] > div,
    [data-baseweb="menu"],
    ul[role="listbox"],
    div[role="listbox"] {{
        background-color: {t['menu_bg']} !important;
        color: {t['text_primary']} !important;
        border: 1px solid {t['card_border']} !important;
        border-radius: 12px !important;
        box-shadow: {t['card_shadow']} !important;
    }}
    [data-testid="stSelectboxVirtualDropdown"] [role="option"],
    [data-testid="stSelectboxVirtualDropdown"] li,
    [data-testid="stSelectboxVirtualDropdown"] div[data-focused],
    li[role="option"],
    div[role="option"] {{
        background-color: {t['menu_bg']} !important;
        color: {t['text_primary']} !important;
    }}
    [data-testid="stSelectboxVirtualDropdown"] [role="option"] *,
    li[role="option"] *,
    div[role="option"] * {{
        color: {t['text_primary']} !important;
    }}
    [data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
    [data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"],
    [data-testid="stSelectboxVirtualDropdown"] [role="option"][data-focused="true"],
    li[role="option"]:hover,
    li[role="option"][aria-selected="true"],
    div[role="option"]:hover,
    div[role="option"][aria-selected="true"] {{
        background-color: {t['menu_hover']} !important;
        color: {t['text_primary']} !important;
    }}

    /* ===== File Uploader Dropzone ===== */
    [data-testid="stFileUploaderDropzone"] {{
        background-color: {t['card_bg']} !important;
        border: 2px dashed {t['btn_border']} !important;
        border-radius: 14px !important;
        color: {t['text_primary']} !important;
    }}
    [data-testid="stFileUploaderDropzone"] * {{
        color: {t['text_secondary']} !important;
    }}
    [data-testid="stFileUploaderDropzone"] button {{
        background-color: {t['btn_bg_solid']} !important;
        background-image: {t['btn_bg_grad']} !important;
        color: {t['btn_text']} !important;
        border: 1px solid {t['btn_border']} !important;
    }}

    /* ===== 3D Glass Chat Messages & Floating Chat Input ===== */
    [data-testid="stChatMessage"] {{
        background-color: {t['card_bg']} !important;
        background-image: {t['chat_bot_bg']} !important;
        border: 1px solid {t['card_border']} !important;
        border-bottom: 3px solid {t['card_lip']} !important;
        border-radius: 18px !important;
        padding: 1rem 1.2rem !important;
        margin-bottom: 0.9rem !important;
        box-shadow: {t['card_shadow']}, inset 0 1px 0 {t['card_highlight']} !important;
    }}
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{
        background-image: {t['chat_user_bg']} !important;
        border-color: {t['btn_border']} !important;
    }}
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] td,
    [data-testid="stChatMessage"] th,
    [data-testid="stChatMessage"] strong {{
        color: {t['text_primary']} !important;
    }}

    [data-testid="stChatInput"] > div {{
        background-color: {t['input_bg']} !important;
        border: 1px solid {t['input_border']} !important;
        border-bottom: 3px solid {t['card_lip']} !important;
        border-radius: 16px !important;
        box-shadow: {t['card_shadow']}, inset 0 1px 0 {t['card_highlight']} !important;
    }}
    [data-testid="stChatInput"] textarea {{
        color: {t['input_text']} !important;
        caret-color: {t['input_text']} !important;
    }}
    [data-testid="stChatInput"] textarea::placeholder {{
        color: {t['text_muted']} !important;
    }}

    /* ===== Expander, Metric, Tabs ===== */
    [data-testid="stExpander"],
    [data-testid="stExpander"] details {{
        background-color: {t['expander_bg']} !important;
        border: 1px solid {t['card_border']} !important;
        border-radius: 14px !important;
    }}
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary * {{
        background-color: transparent !important;
        color: {t['text_primary']} !important;
        font-weight: 600 !important;
    }}
    [data-testid="stMetric"] {{
        background-color: {t['metric_bg']} !important;
        border: 1px solid {t['card_border']} !important;
        border-bottom: 3px solid {t['card_lip']} !important;
        border-radius: 14px !important;
        padding: 0.75rem 0.95rem !important;
        box-shadow: {t['card_shadow']} !important;
    }}
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] * {{
        color: {t['text_primary']} !important;
    }}
    [data-testid="stMetricLabel"] p {{
        color: {t['text_muted']} !important;
    }}
    [data-testid="stTabs"] button[role="tab"] p {{
        color: {t['text_secondary']} !important;
        font-weight: 600 !important;
    }}
    [data-testid="stTabs"] button[aria-selected="true"] p {{
        color: #3b82f6 !important;
    }}

    /* ===== 3D Profile Cards ===== */
    .svec-profile-card {{
        background-color: {t['card_bg']};
        background-image: {t['card_bg_grad']};
        border: 1px solid {t['card_border']};
        border-bottom: 3px solid {t['card_lip']};
        border-radius: 18px;
        padding: 1.15rem 1.2rem;
        margin-bottom: 0.75rem;
        box-shadow: {t['card_shadow']}, inset 0 1px 0 {t['card_highlight']};
        transition: transform 0.22s ease, box-shadow 0.22s ease;
    }}
    .svec-profile-card:hover {{
        transform: translateY(-4px);
        box-shadow: {t['card_hover_shadow']}, inset 0 1px 0 {t['card_highlight']};
    }}
    .svec-profile-head {{
        display: flex;
        align-items: center;
        gap: 0.85rem;
        margin-bottom: 0.65rem;
    }}
    .svec-avatar {{
        width: 48px;
        height: 48px;
        border-radius: 14px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: #ffffff !important;
        font-weight: 800;
        font-size: 0.96rem;
        flex-shrink: 0;
        box-shadow: 0 10px 20px -6px rgba(37, 99, 235, 0.48), inset 0 1px 0 rgba(255, 255, 255, 0.35);
    }}
    .svec-profile-name {{
        font-size: 1.04rem;
        font-weight: 800;
        color: {t['text_primary']};
    }}
    .svec-profile-qual {{
        font-size: 0.8rem;
        color: {t['text_muted']};
    }}
    .svec-profile-dept {{
        font-size: 0.88rem;
        font-weight: 600;
        color: {t['text_secondary']};
        margin-bottom: 0.5rem;
    }}
    .svec-profile-contact {{
        font-size: 0.82rem;
        color: {t['text_muted']};
        line-height: 1.65;
    }}
    .svec-role-pill {{
        display: inline-block;
        padding: 0.16rem 0.6rem;
        border-radius: 999px;
        font-size: 0.7rem;
        font-weight: 700;
        background-color: {t['role_dept_bg']};
        color: {t['role_dept_text']} !important;
        margin-bottom: 0.35rem;
    }}
    .svec-role-admin {{
        background-color: {t['role_admin_bg']};
        color: {t['role_admin_text']} !important;
    }}

    /* ===== Meta & Attachment Pills ===== */
    .svec-meta-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        align-items: center;
        margin-top: 0.55rem;
        margin-bottom: 0.28rem;
    }}
    .svec-meta-pill {{
        font-size: 0.73rem;
        font-weight: 600;
        padding: 0.16rem 0.6rem;
        border-radius: 999px;
        border: 1px solid {t['pill_border']};
        background-color: {t['pill_bg']};
        color: {t['text_secondary']} !important;
    }}
    .svec-meta-full {{
        border-color: {t['pill_full_border']};
        background-color: {t['pill_full_bg']};
        color: {t['pill_full_text']} !important;
    }}
    .svec-meta-rag {{
        border-color: {t['pill_rag_border']};
        background-color: {t['pill_rag_bg']};
        color: {t['pill_rag_text']} !important;
    }}
    .svec-attach-pill {{
        display: inline-block;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.18rem 0.62rem;
        border-radius: 999px;
        border: 1px solid {t['attach_border']};
        background-color: {t['attach_bg']};
        color: {t['attach_text']} !important;
        margin: 0.15rem 0.25rem 0.2rem 0;
    }}
    .svec-section-title {{
        font-size: 0.88rem;
        font-weight: 700;
        color: {t['text_secondary']};
        margin: 0.55rem 0 0.55rem 0;
    }}
    .svec-toolbar-brand {{
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: {t['text_muted']};
        padding-top: 0.5rem;
    }}
    .svec-evidence-title {{
        font-size: 0.9rem;
        font-weight: 700;
        color: {t['text_primary']};
    }}

    /* ===== Responsive Design (Tablet / Mobile / Small Phone) ===== */
    [data-testid="stDataFrame"],
    [data-testid="stTable"] {{
        overflow-x: auto !important;
        -webkit-overflow-scrolling: touch !important;
    }}
    [data-testid="stSegmentedControl"] [role="radiogroup"] {{
        overflow-x: auto !important;
        flex-wrap: nowrap !important;
        -webkit-overflow-scrolling: touch !important;
        scrollbar-width: none !important;
    }}
    [data-testid="stSegmentedControl"] [role="radiogroup"]::-webkit-scrollbar {{
        display: none !important;
    }}
    [data-testid="stSegmentedControl"] button {{
        white-space: nowrap !important;
        flex-shrink: 0 !important;
    }}

    /* Tablet (<= 1024px) */
    @media (max-width: 1024px) {{
        .block-container,
        [data-testid="stMainBlockContainer"] {{
            padding-left: 1.25rem !important;
            padding-right: 1.25rem !important;
            max-width: 100% !important;
        }}
        .svec-hero {{
            padding: 1.35rem 1.45rem !important;
        }}
        .svec-hero h1 {{
            font-size: 1.7rem !important;
        }}
        /* Allow 4- and 5-column blocks to wrap cleanly into 2-3 columns */
        [data-testid="stHorizontalBlock"] {{
            flex-wrap: wrap !important;
            gap: 0.65rem !important;
        }}
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
            min-width: 165px !important;
        }}
    }}

    /* Mobile (<= 768px) */
    @media (max-width: 768px) {{
        .block-container,
        [data-testid="stMainBlockContainer"] {{
            padding-top: 4rem !important;
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
            padding-bottom: 2rem !important;
        }}
        [data-testid="stSidebar"] {{
            max-width: 86vw !important;
        }}
        .svec-toolbar-brand {{
            font-size: 0.68rem !important;
            letter-spacing: 0.04em !important;
            padding-top: 0.15rem !important;
        }}
        .svec-hero {{
            padding: 1.15rem 1.15rem !important;
            border-radius: 16px !important;
        }}
        .svec-hero h1 {{
            font-size: 1.45rem !important;
        }}
        .svec-hero p {{
            font-size: 0.86rem !important;
            line-height: 1.45 !important;
        }}
        .svec-badge {{
            font-size: 0.66rem !important;
            padding: 0.18rem 0.52rem !important;
        }}
        .svec-format-chip {{
            font-size: 0.64rem !important;
            padding: 0.13rem 0.46rem !important;
        }}
        .svec-kpi-card {{
            padding: 0.7rem 0.55rem !important;
            border-radius: 13px !important;
        }}
        .svec-kpi-value {{
            font-size: 1.2rem !important;
        }}
        .svec-kpi-label {{
            font-size: 0.68rem !important;
        }}
        /* Stack wide columns cleanly with touch-friendly widths */
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
            min-width: calc(50% - 0.5rem) !important;
            flex: 1 1 calc(50% - 0.5rem) !important;
        }}
        [data-testid="stButton"] button,
        [data-testid="stDownloadButton"] button {{
            min-height: 44px !important;
            font-size: 0.84rem !important;
            padding: 0.45rem 0.65rem !important;
        }}
        [data-testid="stChatMessage"] {{
            padding: 0.8rem 0.85rem !important;
            border-radius: 14px !important;
        }}
        .svec-profile-card {{
            padding: 0.95rem 0.95rem !important;
            border-radius: 14px !important;
        }}
        .svec-avatar {{
            width: 42px !important;
            height: 42px !important;
            font-size: 0.85rem !important;
        }}
        .svec-meta-pill {{
            font-size: 0.67rem !important;
            padding: 0.12rem 0.48rem !important;
        }}
    }}

    /* Small Phone (<= 480px) */
    @media (max-width: 480px) {{
        .svec-hero h1 {{
            font-size: 1.3rem !important;
        }}
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
            min-width: 100% !important;
            flex: 1 1 100% !important;
        }}
        .svec-profile-head {{
            gap: 0.65rem !important;
        }}
        .svec-kpi-value {{
            font-size: 1.15rem !important;
        }}
    }}
</style>
"""


def get_vector_store() -> SQLiteVectorStore:
    return build_vector_store()


@st.cache_resource
def get_chat_model(model_name: str):
    return create_chat_model(model_override=model_name)


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None
    if "feedback" not in st.session_state:
        st.session_state.feedback = {}
    if "theme_mode" not in st.session_state:
        st.session_state.theme_mode = "dark"
    if "auto_index_attachments" not in st.session_state:
        st.session_state.auto_index_attachments = False
    if "use_live_web" not in st.session_state:
        st.session_state.use_live_web = True
    if "auto_tts" not in st.session_state:
        st.session_state.auto_tts = False
    if "tts_audio" not in st.session_state:
        st.session_state.tts_audio = {}
    if "response_language" not in st.session_state:
        st.session_state.response_language = "auto"


def _initials(name: str) -> str:
    cleaned = re.sub(r"\b(Dr|Mr|Mrs|Ms|Sri|Smt)\.?\s*", "", name, flags=re.IGNORECASE).strip()
    parts = [p for p in re.split(r"\s+", cleaned) if p]
    if not parts:
        return "SV"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def _export_markdown(messages: list[dict]) -> str:
    lines = [
        "# SVEC College Assistant — Conversation Transcript",
        f"_Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_",
        "",
    ]
    for msg in messages:
        role_label = "You" if msg["role"] == "user" else "SVEC Assistant"
        lines.append(f"## {role_label}")
        if msg.get("attachments"):
            lines.append(f"*Attached: {', '.join(msg['attachments'])}*\n")
        lines.append(msg["content"])
        if msg.get("sources"):
            lines.append(f"\n*Sources: {', '.join(msg['sources'])}*")
        lines.append("")
    return "\n".join(lines)


def _render_top_toolbar() -> None:
    left, right = st.columns([3.4, 1.15])
    with left:
        st.markdown(
            '<div class="svec-toolbar-brand">SRI VASAVI ENGINEERING COLLEGE &nbsp;·&nbsp; AI KNOWLEDGE PORTAL</div>',
            unsafe_allow_html=True,
        )
    with right:
        theme_labels = ["🌙 Dark", "☀️ Light"]
        current_label = theme_labels[0] if st.session_state.theme_mode == "dark" else theme_labels[1]
        picked = st.segmented_control(
            "Theme",
            options=theme_labels,
            default=current_label,
            label_visibility="collapsed",
            key="theme_toggle_control",
        )
        if picked is not None:
            new_mode = "dark" if "Dark" in picked else "light"
            if new_mode != st.session_state.theme_mode:
                st.session_state.theme_mode = new_mode
                st.rerun()


def _render_hero_and_kpis(overview: dict) -> None:
    stats = overview.get("stats", {})
    st.markdown(
        """
        <div class="svec-hero-stage">
            <div class="svec-hero">
                <div class="svec-hero-badges">
                    <span class="svec-badge svec-badge-gold">★ Silver Jubilee · 2001–2026</span>
                    <span class="svec-badge">NAAC 'A' Grade</span>
                    <span class="svec-badge">UGC Autonomous</span>
                    <span class="svec-badge">AICTE · JNTU Kakinada</span>
                </div>
                <h1>🎓 SVEC College Assistant</h1>
                <p>Interactive AI knowledge assistant for Sri Vasavi Engineering College — ask using text, voice microphone, or upload PDFs, Word, Excel, PowerPoint, CSV, Audio, and Video files directly.</p>
                <div class="svec-hero-formats">
                    <span class="svec-format-chip">📄 PDF</span>
                    <span class="svec-format-chip">📝 Word (.docx)</span>
                    <span class="svec-format-chip">📊 Excel (.xlsx)</span>
                    <span class="svec-format-chip">📽️ PPTX</span>
                    <span class="svec-format-chip">🧾 CSV / JSON / TXT</span>
                    <span class="svec-format-chip">🎙️ Audio (MP3/WAV/Mic)</span>
                    <span class="svec-format-chip">🎬 Video (MP4/MOV/MKV)</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    kpis = [
        (KPI_ICONS[0], f"{stats.get('total_programs', 0)}", "Programs Offered"),
        (KPI_ICONS[1], f"{stats.get('total_intake', 0):,}", "Annual Seat Intake"),
        (KPI_ICONS[2], f"{stats.get('placement_rate', '75%')}", "Placement Rate"),
        (KPI_ICONS[3], f"{stats.get('faculty', '250+')}", "Faculty Members"),
        (KPI_ICONS[4], f"{stats.get('campus_size', '25 Acres')}", "Green Campus"),
    ]
    cols = st.columns(len(kpis))
    for col, (icon, value, label) in zip(cols, kpis):
        with col:
            st.markdown(
                f"""
                <div class="svec-kpi-card">
                    <div class="svec-kpi-icon">{icon}</div>
                    <div class="svec-kpi-value">{value}</div>
                    <div class="svec-kpi-label">{label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_evidence(evidence: list[dict] | list[EvidenceChunk]) -> None:
    if not evidence:
        return
    with st.expander(f"🔎 Retrieved evidence ({len(evidence)} matching sections)", expanded=False):
        for item in evidence:
            section = item.section if isinstance(item, EvidenceChunk) else item.get("section", "General")
            source = item.source if isinstance(item, EvidenceChunk) else item.get("source", "unknown")
            score = item.score if isinstance(item, EvidenceChunk) else float(item.get("score", 0.0))
            content = item.content if isinstance(item, EvidenceChunk) else item.get("content", "")

            left, right = st.columns([3, 1])
            with left:
                st.markdown(
                    f'<span class="svec-evidence-title">{section}</span> &nbsp;·&nbsp; <code>{source}</code>',
                    unsafe_allow_html=True,
                )
            with right:
                st.caption(f"Relevance: `{score:.2f}`")
            st.progress(max(0.0, min(1.0, score)))
            preview = content if len(content) <= 520 else content[:520].rstrip() + "..."
            st.caption(preview)
            st.divider()


def _render_assistant_meta(msg: dict, msg_idx: int, is_last: bool) -> None:
    mode = msg.get("mode_used", "rag")
    mode_label = "Full Knowledge Base" if mode == "full_kb" else "Semantic RAG"
    if msg.get("has_attachments"):
        mode_label += " + Files"
    if msg.get("web_urls"):
        mode_label += " + Live Web"
    mode_class = "svec-meta-full" if mode == "full_kb" else "svec-meta-rag"
    elapsed = msg.get("elapsed")
    sources = msg.get("sources") or []
    model_used = msg.get("model")
    strategy = msg.get("strategy")

    pills = [f'<span class="svec-meta-pill {mode_class}">⚡ {mode_label}</span>']
    if strategy:
        pills.append(f'<span class="svec-meta-pill">🧭 {strategy}</span>')
    if elapsed is not None:
        pills.append(f'<span class="svec-meta-pill">⏱ {elapsed:.2f}s</span>')
    if model_used:
        pills.append(f'<span class="svec-meta-pill">🤖 {model_used}</span>')
    if sources:
        pills.append(f'<span class="svec-meta-pill">📄 {", ".join(sources)}</span>')

    st.markdown(f'<div class="svec-meta-row">{"".join(pills)}</div>', unsafe_allow_html=True)

    web_urls = msg.get("web_urls") or []
    if web_urls:
        links_md = " &nbsp;·&nbsp; ".join(f"[{url}]({url})" for url in web_urls)
        st.caption(f"🌐 Live website sources: {links_md}")

    if msg.get("evidence"):
        _render_evidence(msg["evidence"])

    # Audio playback if synthesized
    audio_entry = st.session_state.tts_audio.get(msg_idx)
    if audio_entry:
        audio_bytes, voice_used = audio_entry
        st.caption(f"🔊 Voice output ({voice_used})")
        st.audio(audio_bytes, format="audio/mp3")

    if is_last:
        fb_col1, fb_col2, fb_col3, _ = st.columns([0.10, 0.10, 0.22, 0.58])
        current_fb = st.session_state.feedback.get(msg_idx)
        with fb_col1:
            if st.button(
                "👍",
                key=f"fb_up_{msg_idx}",
                type="primary" if current_fb == "up" else "secondary",
                help="Helpful answer",
                width="stretch",
            ):
                st.session_state.feedback[msg_idx] = "up"
                st.toast("Thanks for the feedback!", icon="👍")
                st.rerun()
        with fb_col2:
            if st.button(
                "👎",
                key=f"fb_down_{msg_idx}",
                type="primary" if current_fb == "down" else "secondary",
                help="Needs improvement",
                width="stretch",
            ):
                st.session_state.feedback[msg_idx] = "down"
                st.toast("Feedback noted — try 'Full Knowledge Base' or 'Detailed' mode!", icon="💡")
                st.rerun()
        with fb_col3:
            if st.button(
                "🔊 Read aloud",
                key=f"tts_btn_{msg_idx}",
                help="Synthesize speech in English or Telugu",
                width="stretch",
            ):
                try:
                    with st.spinner("Generating voice audio..."):
                        audio_bytes, voice_name = synthesize_speech(
                            msg["content"],
                            language=st.session_state.response_language,
                        )
                    st.session_state.tts_audio[msg_idx] = (audio_bytes, voice_name)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not synthesize audio: {exc}")

        follow_ups = msg.get("follow_ups") or []
        if follow_ups:
            asked_lower = {
                m["content"].strip().casefold()
                for m in st.session_state.messages
                if m.get("role") == "user"
            }
            fresh_follow_ups = [
                s for s in follow_ups if s.strip().casefold() not in asked_lower
            ]
            if fresh_follow_ups:
                st.markdown('<div class="svec-section-title">Suggested follow-ups</div>', unsafe_allow_html=True)
                fu_cols = st.columns(len(fresh_follow_ups))
                for col, suggestion in zip(fu_cols, fresh_follow_ups):
                    with col:
                        if st.button(
                            suggestion,
                            key=f"fu_{msg_idx}_{hash(suggestion)}",
                            width="stretch",
                        ):
                            st.session_state.pending_question = suggestion
                            st.rerun()


def _process_question(
    question: str,
    vector_store: SQLiteVectorStore,
    chat_model,
    *,
    model_name: str,
    retrieval_mode: str,
    retrieval_strategy: str,
    response_style: str,
    response_language: str,
    top_k: int,
    extra_context: str | None = None,
    attachment_labels: list[str] | None = None,
    extra_sources: list[str] | None = None,
    audio_note: str | None = None,
) -> None:
    prior_history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]

    with st.chat_message("user"):
        if attachment_labels:
            chips = "".join(f'<span class="svec-attach-pill">📎 {lbl}</span>' for lbl in attachment_labels)
            st.markdown(chips, unsafe_allow_html=True)
        if audio_note:
            st.caption(f"🎙️ {audio_note}")
        st.markdown(question)

    web_context: str | None = None
    web_urls: list[str] = []
    if st.session_state.use_live_web:
        try:
            with st.spinner("🌐 Checking live SVEC website (srivasaviengg.ac.in)..."):
                web_context, web_meta = fetch_live_website_context(question, max_pages=3)
                web_urls = [item["url"] for item in web_meta]
        except Exception as exc:
            st.toast(f"Live website unavailable right now ({type(exc).__name__}); using local KB.", icon="⚠️")

    with st.chat_message("assistant"):
        start_time = time.perf_counter()
        try:
            token_stream, sources, evidence, mode_used, follow_ups = prepare_answer_stream(
                question,
                vector_store,
                chat_model,
                history=prior_history,
                k=top_k,
                retrieval_mode=retrieval_mode,
                retrieval_strategy=retrieval_strategy,
                response_style=response_style,
                response_language=response_language,
                extra_context=extra_context,
                extra_sources=extra_sources or (),
                web_context=web_context,
            )
            answer_text = st.write_stream(token_stream)
            if not isinstance(answer_text, str):
                answer_text = str(answer_text)
        except OpenAIError as error:
            st.error(
                f"LLM API request failed: {error}\n\n"
                "Check that your API key is valid and the selected model is available."
            )
            return
        except Exception as error:
            st.error(f"Unexpected error while generating answer: {error}")
            return

        elapsed = time.perf_counter() - start_time
        evidence_dicts = [
            {
                "section": chunk.section,
                "source": chunk.source,
                "content": chunk.content,
                "score": chunk.score,
            }
            for chunk in evidence
        ]

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question,
                "attachments": attachment_labels or [],
                "audio_note": audio_note,
            }
        )
        new_msg_idx = len(st.session_state.messages)
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer_text,
                "sources": sources,
                "evidence": evidence_dicts,
                "mode_used": mode_used,
                "strategy": retrieval_strategy,
                "elapsed": elapsed,
                "model": model_name,
                "follow_ups": follow_ups,
                "has_attachments": bool(extra_context),
                "web_urls": web_urls,
            }
        )

        if st.session_state.auto_tts and answer_text.strip():
            try:
                audio_bytes, voice_name = synthesize_speech(
                    answer_text,
                    language=response_language,
                )
                st.session_state.tts_audio[new_msg_idx] = (audio_bytes, voice_name)
            except Exception:
                pass
        st.rerun()


def _extract_chat_submission(
    submission,
    *,
    auto_index: bool,
) -> tuple[str | None, str | None, list[str], list[str], str | None]:
    """Parse Streamlit chat_input value supporting text, audio mic, and multi-format files."""
    if submission is None:
        return None, None, [], [], None

    if isinstance(submission, str):
        return submission.strip() or None, None, [], [], None

    raw_text = (getattr(submission, "text", None) or "").strip()
    uploaded_files = list(getattr(submission, "files", None) or [])
    audio_file = getattr(submission, "audio", None)

    audio_note: str | None = None
    if audio_file is not None:
        with st.spinner("🎙️ Transcribing voice input with Groq Whisper..."):
            audio_bytes = read_uploaded_file_bytes(audio_file)
            lang_hint = st.session_state.response_language
            transcript = transcribe_audio_bytes(
                audio_bytes,
                filename=getattr(audio_file, "name", "voice_query.wav"),
                language=lang_hint if lang_hint in {"en", "te"} else None,
            )
        if transcript:
            audio_note = "Transcribed from voice recording"
            raw_text = f"{raw_text}\n{transcript}".strip() if raw_text else transcript

    extra_blocks: list[str] = []
    attachment_labels: list[str] = []
    extra_sources: list[str] = []
    rebuilt_index = False

    for file_obj in uploaded_files:
        safe_name = sanitize_filename(file_obj.name)
        file_bytes = read_uploaded_file_bytes(file_obj)
        with st.spinner(f"📥 Processing `{safe_name}`..."):
            if auto_index:
                saved_path, text_content, kind = save_uploaded_to_knowledge_base(file_bytes, safe_name)
                rebuilt_index = True
                extra_sources.append(saved_path.name)
                attachment_labels.append(f"{safe_name} ({kind} · Indexed)")
            else:
                text_content, kind = extract_text_from_bytes(file_bytes, safe_name)
                extra_sources.append(safe_name)
                attachment_labels.append(f"{safe_name} ({kind})")

        if not text_content.strip():
            raise ValueError(f"No readable text or speech found in `{safe_name}`.")
        # Cap individual inline attachment safely so huge books don't blow prompt limits.
        clipped = text_content[:18000]
        if len(text_content) > 18000:
            clipped += "\n\n[...truncated for prompt size; save to Knowledge Base for full indexed search...]"
        extra_blocks.append(f"--- {kind}: {safe_name} ---\n{clipped}")

    if rebuilt_index:
        build_vector_store(force_rebuild=True)

    extra_context = "\n\n".join(extra_blocks) if extra_blocks else None
    if not raw_text and extra_context:
        raw_text = "Summarize the key points, figures, and important details from the attached file(s)."

    return raw_text or None, extra_context, attachment_labels, extra_sources, audio_note


def _render_chat_tab(
    vector_store: SQLiteVectorStore,
    chat_model,
    *,
    model_name: str,
    retrieval_mode: str,
    retrieval_strategy: str,
    response_style: str,
    response_language: str,
    top_k: int,
) -> None:
    if not st.session_state.messages:
        st.markdown(
            '<div class="svec-section-title">✨ Quick questions — click any card (supports English & తెలుగు Telugu, voice mic, files & live website)</div>',
            unsafe_allow_html=True,
        )
        for row_start in range(0, len(STARTER_PROMPTS), 4):
            cols = st.columns(4)
            for col, (icon, label, prompt_text) in zip(cols, STARTER_PROMPTS[row_start : row_start + 4]):
                with col:
                    if st.button(
                        f"{icon}  {label}",
                        key=f"starter_{label}",
                        help=prompt_text,
                        width="stretch",
                    ):
                        st.session_state.pending_question = prompt_text
                        st.rerun()
        st.markdown("")

    total_messages = len(st.session_state.messages)
    for idx, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                if message.get("attachments"):
                    chips = "".join(
                        f'<span class="svec-attach-pill">📎 {lbl}</span>'
                        for lbl in message["attachments"]
                    )
                    st.markdown(chips, unsafe_allow_html=True)
                if message.get("audio_note"):
                    st.caption(f"🎙️ {message['audio_note']}")
            st.markdown(message["content"])
            if message["role"] == "assistant":
                _render_assistant_meta(
                    message,
                    msg_idx=idx,
                    is_last=(idx == total_messages - 1),
                )

    submission = st.chat_input(
        "Ask in English or తెలుగు, click 🎤 to speak, or attach PDF / Word / Excel / PPTX / CSV / Audio / Video...",
        accept_file="multiple",
        file_type=STREAMLIT_FILE_TYPES,
        accept_audio=True,
        max_upload_size=100,
    )

    pending_question = st.session_state.pending_question
    if pending_question:
        st.session_state.pending_question = None
        _process_question(
            pending_question.strip(),
            vector_store,
            chat_model,
            model_name=model_name,
            retrieval_mode=retrieval_mode,
            retrieval_strategy=retrieval_strategy,
            response_style=response_style,
            response_language=response_language,
            top_k=top_k,
        )
        return

    if submission is None:
        return

    try:
        question, extra_context, attachment_labels, extra_sources, audio_note = (
            _extract_chat_submission(
                submission,
                auto_index=st.session_state.auto_index_attachments,
            )
        )
    except Exception as error:
        st.error(f"Could not process attached file or audio: {error}")
        return

    if question:
        _process_question(
            question,
            vector_store,
            chat_model,
            model_name=model_name,
            retrieval_mode=retrieval_mode,
            retrieval_strategy=retrieval_strategy,
            response_style=response_style,
            response_language=response_language,
            top_k=top_k,
            extra_context=extra_context,
            attachment_labels=attachment_labels,
            extra_sources=extra_sources,
            audio_note=audio_note,
        )


def _render_explorer_tab(vector_store: SQLiteVectorStore, overview: dict) -> None:
    sub_programs, sub_leadership, sub_society, sub_files = st.tabs(
        ["🎓 Programs & Fee Calculator", "👨‍🏫 Leadership & HODs", "👥 Society & Contact", "📎 Upload & Raw Chunks"]
    )

    with sub_programs:
        programs = overview.get("programs", [])
        if not programs:
            st.info("No program tables were detected in the knowledge base.")
        else:
            df = pd.DataFrame(programs)
            filter_col, search_col = st.columns([1.2, 2])
            with filter_col:
                levels = ["All"] + list(dict.fromkeys(df["level"].tolist()))
                selected_level = st.selectbox("Degree Level", levels, index=0)
            with search_col:
                prog_query = st.text_input("Filter programs", placeholder="e.g., CSE, AI, Mechanical, VLSI...")

            filtered = df.copy()
            if selected_level != "All":
                filtered = filtered[filtered["level"] == selected_level]
            if prog_query.strip():
                mask = filtered["program"].str.contains(prog_query.strip(), case=False, na=False)
                filtered = filtered[mask]

            m1, m2, m3 = st.columns(3)
            m1.metric("Matching Programs", len(filtered))
            m2.metric("Combined Intake", f"{int(filtered['intake'].sum()):,} seats")
            if not filtered.empty:
                m3.metric(
                    "Annual Fee Range",
                    f"₹{int(filtered['annual_fee_amount'].min()):,} – ₹{int(filtered['annual_fee_amount'].max()):,}",
                )

            display_df = filtered[["level", "program", "duration", "semesters", "intake", "annual_fee"]].rename(
                columns={
                    "level": "Level",
                    "program": "Program",
                    "duration": "Duration",
                    "semesters": "Semesters",
                    "intake": "Intake",
                    "annual_fee": "Annual Fee",
                }
            )
            st.dataframe(display_df, width="stretch", hide_index=True)

            st.markdown("##### 🧮 Quick Tuition Fee Estimator")
            calc_labels = [f"{r['level']} — {r['program']}" for r in programs]
            c1, c2, c3 = st.columns([2.2, 1, 1])
            with c1:
                chosen_idx = st.selectbox(
                    "Select a program",
                    range(len(programs)),
                    format_func=lambda i: calc_labels[i],
                )
            chosen = programs[chosen_idx]
            years = int(re.sub(r"[^\d]", "", chosen["duration"]) or 1)
            total_tuition = chosen["annual_fee_amount"] * years
            with c2:
                st.metric("Annual Tuition", f"₹{chosen['annual_fee_amount']:,}")
            with c3:
                st.metric(f"Total ({years} yrs)", f"₹{total_tuition:,}")
            st.caption(
                f"Intake: **{chosen['intake']} seats** · Duration: **{chosen['duration']} ({chosen['semesters']} semesters)**. "
                "Estimated from listed annual tuition only; hostel, transport, or exam fees are not in the knowledge base."
            )

    with sub_leadership:
        leadership = overview.get("leadership", [])
        leader_query = st.text_input("Search leadership or department", placeholder="e.g., CSE, Dr. Ramesh, AIML, Principal...")
        if leader_query.strip():
            q = leader_query.strip().casefold()
            leadership = [
                p
                for p in leadership
                if q in p["name"].casefold()
                or q in p["department"].casefold()
                or q in p["role"].casefold()
                or q in p["email"].casefold()
            ]
        if not leadership:
            st.info("No matching profiles found.")
        else:
            for row_start in range(0, len(leadership), 2):
                cols = st.columns(2)
                for offset, (col, profile) in enumerate(zip(cols, leadership[row_start : row_start + 2])):
                    idx_color = (row_start + offset) % len(_AVATAR_GRADIENTS)
                    avatar_bg = _AVATAR_GRADIENTS[idx_color]
                    initials = _initials(profile["name"])
                    with col:
                        role_class = (
                            "svec-role-pill svec-role-admin"
                            if profile["role"] != "Head of Department"
                            else "svec-role-pill"
                        )
                        st.markdown(
                            f"""
                            <div class="svec-profile-card">
                                <span class="{role_class}">{profile['role']}</span>
                                <div class="svec-profile-head">
                                    <div class="svec-avatar" style="background:{avatar_bg};">{initials}</div>
                                    <div>
                                        <div class="svec-profile-name">{profile['name']}</div>
                                        <div class="svec-profile-qual">{profile['qualification']}</div>
                                    </div>
                                </div>
                                <div class="svec-profile-dept">{profile['department']}</div>
                                <div class="svec-profile-contact">
                                    📧 {profile['email'] or 'N/A'}<br>
                                    📞 {profile['phone'] or 'N/A'}<br>
                                    🏢 {profile['office'] or 'SVEC Campus'}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        if profile.get("achievements"):
                            with st.expander(f"Key achievements ({len(profile['achievements'])})"):
                                for ach in profile["achievements"]:
                                    st.markdown(f"- {ach}")
                        if st.button(
                            f"Ask assistant about {profile['name']}",
                            key=f"ask_leader_{profile['name']}",
                            width="stretch",
                        ):
                            st.session_state.pending_question = f"Tell me all details and achievements of {profile['name']}."
                            st.session_state.nav_control = "💬 Chat Assistant"
                            st.rerun()

    with sub_society:
        col_left, col_right = st.columns([1.8, 1])
        with col_left:
            st.markdown("##### Sri Vasavi Educational Society Members")
            members = overview.get("society_members", [])
            if members:
                st.dataframe(
                    pd.DataFrame(members).rename(
                        columns={"sno": "S.No", "name": "Member Name", "designation": "Designation"}
                    ),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("No society member table found.")
        with col_right:
            st.markdown("##### Campus Contact")
            st.markdown(
                """
                <div class="svec-profile-card">
                    <span class="svec-role-pill svec-role-admin">Main Campus</span>
                    <div class="svec-profile-name" style="margin-bottom:0.4rem;">Sri Vasavi Engineering College</div>
                    <div class="svec-profile-contact">
                        Pedatadepalli, Tadepalligudem - 534101<br>
                        West Godavari District<br>
                        Andhra Pradesh, India<br><br>
                        📞 08818-284355, 284344<br>
                        📧 principal@srivasaviengg.ac.in
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("##### Quick Links Mentioned in KB")
            st.markdown(
                "- AICTE Idea Lab\n- ACE Club & GDG SVEC\n- LMS Portal & E_CAP\n"
                "- Online Fee Payment & Consultancy Fee\n- Grievance Cell, Alumni, Best Outgoing Student"
            )

    with sub_files:
        st.markdown("##### 📎 Upload Multi-Format Files to the Knowledge Base")
        st.caption(
            "Supported: **PDF** (`.pdf`), **Word** (`.docx`), **Excel** (`.xlsx`/`.xlsm`), "
            "**PowerPoint** (`.pptx`), **Text/Data** (`.txt`, `.md`, `.csv`, `.tsv`, `.json`), "
            "**Audio** (`.mp3`, `.wav`, `.m4a`, `.ogg`, `.flac`), and **Video** (`.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`). "
            "Audio and video are automatically transcribed using Groq Whisper (`whisper-large-v3-turbo`)."
        )
        uploaded_files = st.file_uploader(
            "Drop one or more files to extract, save, and index permanently",
            type=STREAMLIT_FILE_TYPES,
            accept_multiple_files=True,
        )
        if uploaded_files:
            if st.button(f"Extract & index {len(uploaded_files)} file(s)", type="primary"):
                saved_summary: list[str] = []
                for file_obj in uploaded_files:
                    try:
                        with st.spinner(f"Processing `{file_obj.name}`..."):
                            data = read_uploaded_file_bytes(file_obj)
                            saved_path, extracted, kind = save_uploaded_to_knowledge_base(data, file_obj.name)
                            saved_summary.append(
                                f"- **{file_obj.name}** ({kind}) → `{saved_path.name}` ({len(extracted):,} chars extracted)"
                            )
                    except Exception as error:
                        st.error(f"Failed to process `{file_obj.name}`: {error}")

                if saved_summary:
                    build_vector_store(force_rebuild=True)
                    st.success("Indexed into the SVEC Knowledge Base:\n" + "\n".join(saved_summary))
                    st.rerun()

        st.markdown("##### 🌐 Sync Live SVEC Website into Permanent Knowledge Base")
        st.caption(
            f"Snapshots homepage, admissions, contact, NBA, NIRF, UGC disclosures, and department pages from `{DEFAULT_COLLEGE_WEBSITE_URL}` into `data/svec_website_live.txt`. "
            f"OCR status: `{describe_ocr_status()['label']}`."
        )
        sync_col1, sync_col2 = st.columns([1.2, 1])
        with sync_col1:
            if st.button("🌐 Sync srivasaviengg.ac.in now", width="stretch"):
                with st.spinner("Fetching live pages from srivasaviengg.ac.in..."):
                    result = run_sync_once()
                if result["last_ok"]:
                    st.success(f"Synced **{result['pages_synced']}** live pages → `{result['saved_file']}` (`{result['indexed_chunks']}` chunks)!")
                    st.rerun()
                else:
                    st.error(f"Website sync failed: {result['error']}")
        with sync_col2:
            st.caption(
                f"Periodic sync: **{'Running' if get_sync_status()['running'] else 'Off'}**"
                + (f" (every {get_sync_status()['interval_hours']}h)" if get_sync_status().get("interval_hours") else "")
            )

        st.markdown("##### Indexed Source Files")
        files = overview.get("files", [])
        if files:
            st.dataframe(pd.DataFrame(files), width="stretch", hide_index=True)

        st.markdown("##### Browse Deduplicated Indexed Sections")
        all_docs = vector_store.get_all_documents()
        chunk_search = st.text_input("Search inside indexed chunks", placeholder="e.g., NAAC, ₹77,200, patent, society...")
        matching_docs = [
            doc
            for doc in all_docs
            if not chunk_search.strip()
            or chunk_search.strip().casefold() in doc.page_content.casefold()
            or chunk_search.strip().casefold() in str(doc.metadata.get("section", "")).casefold()
        ]
        st.caption(f"Showing {len(matching_docs)} of {len(all_docs)} unique chunks.")
        for doc in matching_docs:
            section = doc.metadata.get("section", "General")
            source = doc.metadata.get("source", "unknown")
            with st.expander(f"{section}  ·  {source} ({len(doc.page_content)} chars)"):
                st.text(doc.page_content)


def _render_rag_inspector_tab(vector_store: SQLiteVectorStore) -> None:
    st.markdown("##### 🔍 Test Local Retrieval & Hybrid RRF (No LLM Call)")
    st.caption(
        "Compare `hybrid_rrf` (Word + Char N-gram + optional Dense Embeddings via RRF), `hybrid_dense`, and pure `tfidf` cosine scoring."
    )
    c1, c2, c3 = st.columns([2.4, 1.1, 0.9])
    with c1:
        test_query = st.text_input(
            "Query",
            value="What is the B.Tech CSE annual fee and seat intake?",
            placeholder="Try English or Telugu: ఫీజు ఎంత, CSE HOD ఎవరు, placements...",
        )
    with c2:
        inspect_strategy = st.selectbox(
            "Strategy",
            options=["hybrid_rrf", "hybrid_dense", "tfidf"],
            index=0,
        )
    with c3:
        inspect_k = st.slider("Top-K", min_value=1, max_value=10, value=5)

    if test_query.strip():
        hits = vector_store.similarity_search_with_scores(
            test_query.strip(),
            k=inspect_k,
            strategy=inspect_strategy,
        )
        if not hits:
            st.warning("No matching chunks found in strict mode (in Auto mode, Full-KB fallback handles it!).")
        else:
            for rank, (doc, score) in enumerate(hits, start=1):
                section = doc.metadata.get("section", "General")
                source = doc.metadata.get("source", "unknown")
                with st.container(border=True):
                    col_l, col_r = st.columns([3, 1])
                    with col_l:
                        st.markdown(
                            f'<span class="svec-evidence-title">#{rank} · {section}</span> &nbsp; <code>{source}</code>',
                            unsafe_allow_html=True,
                        )
                    with col_r:
                        st.markdown(f"**Score:** `{score:.4f}`")
                    st.progress(max(0.0, min(1.0, score)))
                    st.text(doc.page_content[:650] + ("..." if len(doc.page_content) > 650 else ""))


def _render_benchmarks_tab() -> None:
    st.markdown("##### 📊 Automated Groq Model Evaluation Benchmarks")
    results_path = PROJECT_ROOT / "evals" / "results.json"
    if not results_path.exists():
        st.info(
            "No benchmark results found yet. Run:\n\n"
            "`uv run python -m evals.run_eval`\n\n"
            "to evaluate exact-match accuracy, fact recall, and mean/P95 latency across all Groq models."
        )
        return

    payload = json.loads(results_path.read_text(encoding="utf-8"))
    st.caption(
        f"Last run (UTC): `{payload.get('timestamp_utc', 'N/A')}` · "
        f"Strategy: `{payload.get('retrieval_strategy', 'hybrid_rrf')}` · "
        f"Mode: `{payload.get('retrieval_mode', 'auto')}`"
    )
    models = payload.get("models", [])
    if not models:
        st.warning("Benchmark file has no model entries.")
        return

    summary_rows = [
        {
            "Model": m["model"],
            "Exact-Match (%)": m["exact_match_pct"],
            "Fact Recall (%)": m["mean_fact_recall_pct"],
            "Mean Latency (s)": m["mean_latency_sec"],
            "P95 Latency (s)": m["p95_latency_sec"],
            "Passed": f"{m['exact_passes']} / {m['total_questions']}",
        }
        for m in models
    ]
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    chart_df = pd.DataFrame(summary_rows).set_index("Model")
    with c1:
        st.markdown("**Exact-Match Accuracy (%)**")
        st.bar_chart(chart_df[["Exact-Match (%)"]])
    with c2:
        st.markdown("**Mean & P95 Latency (s)**")
        st.bar_chart(chart_df[["Mean Latency (s)", "P95 Latency (s)"]])

    for m in models:
        with st.expander(f"Detailed breakdown — `{m['model']}` ({m['exact_passes']}/{m['total_questions']} passed)"):
            detail_df = pd.DataFrame(m.get("results", []))
            if not detail_df.empty:
                st.dataframe(
                    detail_df[["id", "category", "passed", "fact_recall", "latency_sec", "mode_used", "missing"]],
                    width="stretch",
                    hide_index=True,
                )


def _sync_streamlit_secrets_to_env() -> None:
    """Expose top-level Streamlit Community Cloud secrets in os.environ."""
    try:
        for key, value in st.secrets.items():
            if isinstance(value, str) and key not in os.environ:
                os.environ[key] = value
    except Exception:
        pass


def main() -> None:
    st.set_page_config(
        page_title="SVEC College Assistant",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _sync_streamlit_secrets_to_env()
    _init_session_state()
    st.markdown(build_theme_css(st.session_state.theme_mode), unsafe_allow_html=True)

    try:
        provider_info = describe_active_provider()
        vector_store = get_vector_store()
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        st.error(str(error))
        st.stop()

    overview = parse_college_overview()

    with st.sidebar:
        st.markdown(
            f"""
            <div class="svec-sidebar-brand">
                <div class="svec-sidebar-brand-title">🎓 SVEC Assistant</div>
                <div class="svec-sidebar-brand-sub">
                    <strong>Provider:</strong> {provider_info['provider_label']}<br>
                    <strong>Model:</strong> <code>{provider_info['model']}</code><br>
                    <strong>Theme:</strong> {"🌙 Obsidian 3D Dark" if st.session_state.theme_mode == "dark" else "☀️ Pearl 3D Light"}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_model = st.selectbox(
            "Model",
            options=provider_info["available_models"],
            index=0,
            help="Auto-detected compatible models for your configured API provider.",
        )

        retrieval_label = st.selectbox(
            "Answer Mode",
            options=[
                "Auto (Smart Full-KB + RAG)",
                "Full Knowledge Base",
                "Strict Top-K RAG",
            ],
            index=0,
            help=(
                "Auto uses the complete deduplicated knowledge base for broad/comparison/math "
                "questions and fast top-K retrieval for focused lookups."
            ),
        )
        retrieval_mode = {
            "Auto (Smart Full-KB + RAG)": "auto",
            "Full Knowledge Base": "full",
            "Strict Top-K RAG": "rag",
        }[retrieval_label]

        style_label = st.selectbox(
            "Response Style",
            options=["Balanced", "Concise", "Detailed", "Structured Tables"],
            index=0,
        )
        response_style = {
            "Balanced": "balanced",
            "Concise": "concise",
            "Detailed": "detailed",
            "Structured Tables": "structured",
        }[style_label]

        retrieval_strategy_label = st.selectbox(
            "Retrieval Ranker",
            options=[
                "Hybrid RRF (Word + Char)",
                "Hybrid Dense + RRF (API / ST)",
                "TF-IDF Cosine",
            ],
            index=0,
            help="RRF fuses multiple rank lists cleanly (1 / (60 + rank)). Add EMBEDDING_API_KEY or sentence-transformers for true dense vectors.",
        )
        retrieval_strategy = {
            "Hybrid RRF (Word + Char)": "hybrid_rrf",
            "Hybrid Dense + RRF (API / ST)": "hybrid_dense",
            "TF-IDF Cosine": "tfidf",
        }[retrieval_strategy_label]
        dense_info = describe_dense_embedding_status()
        st.caption(f"Ranker backend: `{dense_info['label']}`")

        lang_label = st.selectbox(
            "Language (EN / తెలుగు)",
            options=["Auto-Detect", "English", "తెలుగు (Telugu)", "Bilingual (EN + TE)"],
            index=0,
        )
        st.session_state.response_language = {
            "Auto-Detect": "auto",
            "English": "en",
            "తెలుగు (Telugu)": "te",
            "Bilingual (EN + TE)": "bilingual",
        }[lang_label]

        top_k = st.slider(
            "Top-K Evidence Chunks",
            min_value=2,
            max_value=8,
            value=5,
            help="Number of top matching sections displayed as retrieved evidence.",
        )

        st.toggle(
            "🌐 Include live SVEC website",
            key="use_live_web",
            help="Fetches live info from https://srivasaviengg.ac.in (cached 30 min) alongside the local knowledge base.",
        )
        st.toggle(
            "🔊 Auto-speak answers (TTS)",
            key="auto_tts",
            help=f"Automatically reads replies aloud using {DEFAULT_EN_VOICE} (English) or {DEFAULT_TE_VOICE} (Telugu).",
        )
        st.toggle(
            "Auto-index chat uploads to KB",
            key="auto_index_attachments",
            help="When enabled, files attached in the chat bar (PDF, Word, Excel, Audio, Video, etc.) are also saved and indexed permanently.",
        )

        web_status = get_website_cache_status()
        sync_status = get_sync_status()
        if web_status["pages_cached"]:
            st.caption(f"Website cache: `{web_status['pages_cached']}` pages ({web_status['last_synced_age_sec']}s ago)")
        if sync_status.get("last_run_utc"):
            badge = "✅" if sync_status.get("last_ok") else "⚠️"
            st.caption(f"Last KB sync: {badge} `{sync_status.get('pages_synced', 0)}` pages")

        auto_sync_on = st.toggle(
            "⏱️ Auto-sync website (every 6h)",
            value=sync_status["running"],
            help="Runs a background daemon that refreshes campus notices from https://srivasaviengg.ac.in/ every 6 hours and rebuilds the SQLite index.",
        )
        if auto_sync_on and not sync_status["running"]:
            start_periodic_website_sync(interval_hours=6.0, run_immediately=False)
            st.toast("Periodic 6h website sync started!", icon="⏱️")
        elif not auto_sync_on and sync_status["running"]:
            stop_periodic_website_sync()
            st.toast("Periodic website sync stopped.", icon="⏹️")

        ocr_info = describe_ocr_status()
        st.caption(f"PDF OCR: `{ocr_info['label']}`")
        if st.button("🔄 Refresh website cache", width="stretch"):
            clear_website_cache()
            st.toast("Website cache cleared!", icon="🌐")

        st.divider()
        sources = vector_store.list_sources()
        st.markdown(f"**Knowledge Base:** `{vector_store.count()}` chunks · `{', '.join(sources)}`")
        if st.button("🔄 Rebuild vector index", width="stretch"):
            with st.spinner("Rebuilding local SQLite index..."):
                build_vector_store(force_rebuild=True)
            st.toast("Vector index rebuilt!", icon="✅")
            st.rerun()

        st.divider()
        turns = sum(1 for m in st.session_state.messages if m["role"] == "user")
        st.caption(f"Conversation turns: **{turns}**")
        if st.button("🗑️ New / Clear Chat", width="stretch", disabled=not st.session_state.messages):
            st.session_state.messages = []
            st.session_state.feedback = {}
            st.session_state.pending_question = None
            st.rerun()

        if st.session_state.messages:
            st.download_button(
                "⬇️ Export Markdown",
                data=_export_markdown(st.session_state.messages),
                file_name="svec_chat_transcript.md",
                mime="text/markdown",
                width="stretch",
            )
            st.download_button(
                "⬇️ Export JSON",
                data=json.dumps(st.session_state.messages, indent=2, ensure_ascii=False),
                file_name="svec_chat_transcript.json",
                mime="application/json",
                width="stretch",
            )

    try:
        chat_model = get_chat_model(selected_model)
    except (RuntimeError, ValueError) as error:
        st.error(str(error))
        st.stop()

    _render_top_toolbar()
    _render_hero_and_kpis(overview)

    st.markdown("")
    views = ["💬 Chat Assistant", "📚 Knowledge Explorer", "🔍 RAG Inspector", "📊 Benchmarks"]
    if "nav_control" not in st.session_state or st.session_state.nav_control not in views:
        st.session_state.nav_control = views[0]

    selected_view = st.segmented_control(
        "Navigation",
        options=views,
        label_visibility="collapsed",
        key="nav_control",
    )
    if selected_view is None:
        selected_view = views[0]

    if selected_view == "💬 Chat Assistant":
        _render_chat_tab(
            vector_store,
            chat_model,
            model_name=selected_model,
            retrieval_mode=retrieval_mode,
            retrieval_strategy=retrieval_strategy,
            response_style=response_style,
            response_language=st.session_state.response_language,
            top_k=top_k,
        )
    elif selected_view == "📚 Knowledge Explorer":
        _render_explorer_tab(vector_store, overview)
    elif selected_view == "🔍 RAG Inspector":
        _render_rag_inspector_tab(vector_store)
    else:
        _render_benchmarks_tab()


if __name__ == "__main__":
    main()
