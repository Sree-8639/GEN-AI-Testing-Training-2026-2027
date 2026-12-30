from pathlib import Path
import re
from typing import Any

from langchain_core.documents import Document

from app.multimodal import (
    EXCEL_EXTENSIONS,
    PDF_EXTENSIONS,
    PPTX_EXTENSIONS,
    TEXT_EXTENSIONS,
    WORD_EXTENSIONS,
    extract_text_from_file,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_INGEST_EXTENSIONS = (
    TEXT_EXTENSIONS | PDF_EXTENSIONS | WORD_EXTENSIONS | EXCEL_EXTENSIONS | PPTX_EXTENSIONS
)

_PROGRAM_LEVEL_MAP = {
    "b.tech programs": "B.Tech",
    "m.tech programs": "M.Tech",
    "mba program": "MBA",
    "diploma programs": "Diploma",
}

_FEE_PATTERN = re.compile(r"₹\s*([\d,]+)")
_EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE_PATTERN = re.compile(r"08818-\d+(?:\(O\))?(?:[,\s-]*\(?(?:Ex\.?|Ext:?)\s*\d+\)?)?", re.IGNORECASE)


def load_documents(data_dir: str | Path | None = None) -> list[Document]:
    """Load non-empty text, PDF, Word, Excel, PowerPoint, CSV, and JSON files from data/."""
    data_path = Path(data_dir) if data_dir is not None else PROJECT_ROOT / "data"
    if not data_path.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    documents = []
    for file_path in sorted(data_path.iterdir()):
        if not file_path.is_file():
            continue
        ext = file_path.suffix.lower()
        if ext not in SUPPORTED_INGEST_EXTENSIONS:
            continue
        if ext == ".txt":
            text = file_path.read_text(encoding="utf-8").strip()
            file_type = "txt"
        else:
            text, kind = extract_text_from_file(file_path)
            text = text.strip()
            file_type = kind.lower()
        if text:
            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": file_path.name, "file_type": file_type},
                )
            )

    if not documents:
        raise ValueError(f"No non-empty .txt or supported document files found in {data_path}")
    return documents


def list_data_files(data_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Return metadata for all supported non-empty files in the data directory."""
    data_path = Path(data_dir) if data_dir is not None else PROJECT_ROOT / "data"
    if not data_path.is_dir():
        return []
    files: list[dict[str, Any]] = []
    for file_path in sorted(data_path.iterdir()):
        if not file_path.is_file():
            continue
        ext = file_path.suffix.lower()
        if ext not in SUPPORTED_INGEST_EXTENSIONS:
            continue
        size_bytes = file_path.stat().st_size
        try:
            if ext == ".txt":
                text = file_path.read_text(encoding="utf-8").strip()
                kind = "TXT"
            else:
                text, kind = extract_text_from_file(file_path)
                text = text.strip()
        except Exception:
            text = ""
            kind = ext.lstrip(".").upper()
        if text:
            files.append(
                {
                    "name": file_path.name,
                    "type": kind,
                    "size_bytes": size_bytes,
                    "chars": len(text),
                    "lines": len(text.splitlines()),
                }
            )
    return files


def parse_programs(text: str) -> list[dict[str, Any]]:
    """Parse deduplicated program rows from tab-separated program tables."""
    programs: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    current_level: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lower = line.casefold()
        if lower in _PROGRAM_LEVEL_MAP:
            current_level = _PROGRAM_LEVEL_MAP[lower]
            continue
        if line.startswith("===") or line.startswith("---"):
            current_level = None
            continue
        if current_level is None:
            continue
        parts = [part.strip() for part in line.split("\t") if part.strip()]
        if len(parts) != 5 or parts[0].casefold() == "program":
            continue
        name, duration, semesters_str, intake_str, fee_str = parts
        key = (current_level, name.casefold())
        if key in seen:
            continue
        seen.add(key)

        intake = int(re.sub(r"[^\d]", "", intake_str)) if re.search(r"\d", intake_str) else 0
        semesters = int(re.sub(r"[^\d]", "", semesters_str)) if re.search(r"\d", semesters_str) else 0
        fee_match = _FEE_PATTERN.search(fee_str)
        annual_fee_amount = int(fee_match.group(1).replace(",", "")) if fee_match else 0

        programs.append(
            {
                "level": current_level,
                "program": name,
                "duration": duration,
                "semesters": semesters,
                "intake": intake,
                "annual_fee": fee_str,
                "annual_fee_amount": annual_fee_amount,
            }
        )
    return programs


def parse_leadership(text: str) -> list[dict[str, Any]]:
    """Parse Principal, Technical Director, and HOD profiles from separator blocks."""
    blocks = re.split(r"={10,}", text)
    profiles: list[dict[str, Any]] = []

    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue

        # Principal profile
        if any("Principal Profile" in line for line in lines):
            name_match = re.search(r"(Dr\.\s+[A-Za-z.\s]+?)\s+is\s+a\s+", block)
            profiles.append(
                {
                    "name": name_match.group(1).strip() if name_match else "Principal",
                    "role": "Principal",
                    "department": "Administration",
                    "qualification": "Ph.D. (JNTU Kakinada)",
                    "email": "principal@srivasaviengg.ac.in",
                    "phone": "08818-284355",
                    "office": "Principal's Office",
                    "achievements": [
                        "Over two decades of experience in engineering education",
                        "Former Professor, HOD (EEE), and Dean of Student Affairs",
                        "AICTE-QIP-PG in Robotics & AI from IIT Bhubaneswar",
                        "Life member of ISTE, IETE, and IE(I)",
                    ],
                }
            )
            continue

        # Technical Director profile
        if any("Technical Director" in line for line in lines):
            email_match = _EMAIL_PATTERN.search(block)
            phone_match = _PHONE_PATTERN.search(block)
            profiles.append(
                {
                    "name": "Sri. Checka Apparao",
                    "role": "Technical Director",
                    "department": "Administration",
                    "qualification": "B.Tech, M.S. (Computer Science)",
                    "email": email_match.group(0) if email_match else "",
                    "phone": phone_match.group(0) if phone_match else "",
                    "office": "Director's Office, Administrative Block",
                    "achievements": [
                        "Director (Technical) at SVEC since 2016",
                        "8 years US IT industry experience (PM, Architect, SysAdmin, HR Manager)",
                        "9 years US entrepreneurship experience",
                    ],
                }
            )
            continue

        # HOD profiles
        email_match = _EMAIL_PATTERN.search(block)
        if not email_match or "hod_" not in email_match.group(0).casefold():
            continue

        name = lines[0]
        qualification = lines[1] if len(lines) > 1 else ""
        phone_match = _PHONE_PATTERN.search(block)

        departments: list[str] = []
        office = ""
        achievements: list[str] = []
        in_departments = False
        in_achievements = False

        for line in lines[2:]:
            lower = line.casefold()
            if "head of" in lower and "department" in lower:
                in_departments = True
                continue
            if "key achievements" in lower:
                in_departments = False
                in_achievements = True
                continue
            if _EMAIL_PATTERN.search(line) or "08818-" in line:
                in_departments = False
                continue
            if in_achievements:
                achievements.append(line)
            elif in_departments:
                departments.append(line)
            elif line.endswith("Dept"):
                office = line

        profiles.append(
            {
                "name": name,
                "role": "Head of Department",
                "department": " / ".join(departments) if departments else office,
                "qualification": qualification,
                "email": email_match.group(0),
                "phone": phone_match.group(0) if phone_match else "",
                "office": office,
                "achievements": achievements,
            }
        )

    return profiles


def parse_society_members(text: str) -> list[dict[str, str]]:
    """Parse the Sri Vasavi Educational Society member table."""
    members: list[dict[str, str]] = []
    in_table = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("SNo\tMembers\tDesignation"):
            in_table = True
            continue
        if not in_table:
            continue
        if line.startswith("Contact Information") or not line:
            break
        parts = [part.strip() for part in line.split("\t") if part.strip()]
        if len(parts) == 3 and parts[0].isdigit():
            members.append(
                {
                    "sno": parts[0],
                    "name": parts[1],
                    "designation": parts[2],
                }
            )
    return members


def parse_college_overview(data_dir: str | Path | None = None) -> dict[str, Any]:
    """Build structured overview data from the knowledge base files for the UI."""
    try:
        docs = load_documents(data_dir)
    except (FileNotFoundError, ValueError):
        return {
            "files": [],
            "programs": [],
            "leadership": [],
            "society_members": [],
            "stats": {},
        }

    combined = "\n\n".join(doc.page_content for doc in docs)
    programs = parse_programs(combined)
    leadership = parse_leadership(combined)
    society_members = parse_society_members(combined)

    total_intake = sum(item["intake"] for item in programs)
    btech_count = sum(1 for item in programs if item["level"] == "B.Tech")
    mtech_count = sum(1 for item in programs if item["level"] == "M.Tech")
    mba_count = sum(1 for item in programs if item["level"] == "MBA")
    diploma_count = sum(1 for item in programs if item["level"] == "Diploma")

    return {
        "files": list_data_files(data_dir),
        "programs": programs,
        "leadership": leadership,
        "society_members": society_members,
        "stats": {
            "established": "2001",
            "years": "25 Years",
            "placement_rate": "75%",
            "companies": "80+",
            "campus_size": "25 Acres",
            "faculty": "250+",
            "phd_faculty": "30%",
            "alumni_students": "30,000+",
            "accreditation": "NAAC 'A'",
            "total_programs": len(programs),
            "btech_count": btech_count,
            "mtech_count": mtech_count,
            "mba_count": mba_count,
            "diploma_count": diploma_count,
            "total_intake": total_intake,
            "research_funding": "₹1+ Cr",
            "hod_count": sum(1 for p in leadership if p["role"] == "Head of Department"),
        },
    }
