"""
Utility classes for the announcement crawler: storage management and metadata I/O.

Provides helpers for reading/writing per-date announcement JSON files and
tracking which dates have already been crawled.
"""
from __future__ import annotations

import json
import re
import threading
import hashlib
import pandas as pd
from typing import Any
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime

from src.proj import CALENDAR , DB , Proj , Base , Save , Load , PATH , Logger
from src.proj.db.io.output_lock import output_lock
from .const import ExchangeType , BJTZ

__all__ = [
    'range_dates' , 'parse_jsonp' , '_now_iso' , 
    'CrawlerLogger' , 'Announcement' , 'AnnouncementExporter' , 
    'sse_parse_groups' , 'bse_query_body'
]

def _now_iso() -> str:
    return datetime.now(tz=BJTZ).replace(microsecond=0).isoformat()

class _PathLock:
    locks_guard = threading.Lock()
    locks: dict[str, threading.Lock] = {}

    @classmethod
    def get(cls, path: Path) -> threading.Lock:
        key = str(path.resolve())
        with cls.locks_guard:
            if key not in cls.locks:
                cls.locks[key] = threading.Lock()
            return cls.locks[key]

def range_dates(start: int, end: int , step: int = 1) -> list[tuple[int , int]]:
    start, end = CALENDAR.update_schedule(start, end)
    d_start = start
    date_tuples: list[tuple[int , int]] = []
    while d_start <= end:
        d_end = CALENDAR.cd(d_start , step - 1)
        date_tuples.append((d_start , min(d_end , end)))
        d_start = CALENDAR.cd(d_end , 1)
    return date_tuples

def parse_jsonp(text: str) -> object:
    text = text.strip()
    m = re.match(r"^[a-zA-Z0-9_$]+\((.*)\)\s*;?\s*$", text, re.DOTALL)
    if not m:
        CrawlerLogger.error(f"Invalid JSONP response ({len(text)} characters)")
        raise ValueError("Response is not JSONP format")
    return json.loads(m.group(1))

class CrawlerLogger(Base.BoundLogger):
    _class_vb_level = Proj.vb.get('crawler')
    _class_indent = 1

    @classmethod
    def success(cls , *msgs):
        cls.logger.success(*msgs , add_prefix = True)
    @classmethod
    def alert(cls , *msgs):
        cls.logger.alert1(*msgs , add_prefix = True)
    @classmethod
    def note(cls , *msgs):
        cls.logger.note(*msgs , add_prefix = True)
    @classmethod
    def stdout(cls , *msgs):
        cls.logger.stdout(*msgs , add_prefix = True)
    @classmethod
    def error(cls , *msgs):
        cls.logger.error(*msgs , add_prefix = True)

@dataclass
class Announcement:
    exchange: ExchangeType
    sec_code: str
    sec_name: str
    source_id: str
    title: str
    category: str
    announce_date: int
    detail_path: str
    crawled_at: str
    secid: int
    date: int

    def __bool__(self) -> bool:
        return bool(self.sec_code)

    @property
    def key(self) -> tuple[str , str, str, int]:
        return (self.exchange, self.source_id, self.title, self.announce_date)
 
    @classmethod
    def from_sse(cls , raw : dict[str, Any]) -> Announcement:
        crawled_iso = _now_iso()
        pdf_base_url = "https://static.sse.com.cn/disclosure"
        rel_path = str(raw.get("URL") or "").strip()
        code = str(raw.get("SECURITY_CODE") or "").strip()
        name = str(raw.get("SECURITY_NAME") or "").strip()
        date = cls.to_date_int(str(raw.get("SSEDATE") or "").strip())
        source_id = str(raw.get("ORG_BULLETIN_ID") or raw.get("URL") or "").strip()
        title = str(raw.get("TITLE") or "").strip()
        category = str(raw.get("BULLETIN_TYPE_DESC") or "").strip()
        return cls(
            exchange=ExchangeType.SSE,
            sec_code=f'{code:0>6s}.SH',
            sec_name=name,
            source_id=source_id,
            title=title,
            category=category,
            announce_date=date,
            detail_path=cls.to_absolute_url(rel_path , pdf_base_url),
            crawled_at=crawled_iso,
            secid= int(code),
            date=date,
        )

    @classmethod
    def from_szse(cls, raw: dict[str, Any]) -> Announcement:
        crawled_iso = _now_iso()
        pdf_base_url = "https://disc.static.szse.cn/download"
        codes = raw.get("secCode") or []
        names = raw.get("secName") or []
        code = str(codes[0] if isinstance(codes, list) and codes else "").strip()
        name = str(names[0] if isinstance(names, list) and names else "").strip()
        date = cls.to_date_int(str(raw.get("publishTime") or "").strip())
        title = str(raw.get("title") or "").strip()
        rel_path = str(raw.get("attachPath") or "").strip()
        source_id = str(raw.get("annId") or raw.get("id") or "").strip()
        return cls(
            exchange=ExchangeType.SZSE,
            sec_code=f'{code:0>6s}.SZ' ,
            sec_name=name,
            title=title,
            category="",
            announce_date=date,
            detail_path=cls.to_absolute_url(rel_path , pdf_base_url),
            source_id=source_id,
            crawled_at=crawled_iso,
            secid = int(code),
            date=date,
        )

    @classmethod
    def from_bse(cls, raw: dict[str, Any]) -> Announcement:
        crawled_iso = _now_iso()
        pdf_base_url = "https://www.bse.cn"
        title = (str(raw.get("disclosureTitle") or "") + str(raw.get("disclosurePostTitle") or "")).strip()
        m = re.match(r"^\[([^\]]+)\]", title)
        if m:
            category = m.group(1).strip()
        else:
            category = str(raw.get("disclosureType") or "").strip()
        date = cls.to_date_int(str(raw.get("publishDate") or "").strip())
        rel_path = str(raw.get("destFilePath") or "").strip()
        code = str(raw.get("companyCd") or "").strip()
        name = str(raw.get("companyName") or "").strip()
        source_id = f'{code}|{date}|{title}'
        return cls(
            exchange=ExchangeType.BSE,
            sec_code=f'{code:0>6s}.BJ' ,
            sec_name=name,
            title=title,
            category=category,
            announce_date=date,
            detail_path=cls.to_absolute_url(rel_path , pdf_base_url),
            source_id=source_id,
            crawled_at=crawled_iso,
            secid = int(code),
            date=date,
        )

    @classmethod
    def to_date_int(cls, value: str) -> int:
        """Normalize ``YYYY-MM-DD``、``YYYYMMDD`` or string with time to ``%Y%m%d``."""
        v = (value or "").strip()
        if not v:
            return -1
        if len(v) >= 10 and v[4] == "-" and v[7] == "-":
            return int(f"{v[:4]}{v[5:7]}{v[8:10]}")
        digits = "".join(c for c in v if c.isdigit())
        if len(digits) >= 8:
            return int(digits[:8])
        return -1

    @classmethod
    def to_absolute_url(cls, rel: str, base: str = '') -> str:
        """Concatenate the internal path returned by each exchange to a directly accessible https URL."""
        p = (rel or "").strip()
        if not p:
            return ""
        if p.startswith("http://") or p.startswith("https://"):
            return p
        if not base:
            return p
        if not p.startswith("/"):
            p = "/" + p
        return base + p

    @classmethod
    def df_columns(cls) -> list[str]:
        return [
            "exchange",
            "sec_code",
            "sec_name",
            "title",
            "category",
            "announce_date",
            "detail_path",
            "source_id",
            "crawled_at",
            "secid",
            "date",
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "exchange": self.exchange,
            "sec_code": self.sec_code,
            "sec_name": self.sec_name,
            "title": self.title,
            "category": self.category,
            "announce_date": self.announce_date,
            "detail_path": self.detail_path,
            "source_id": self.source_id,
            "crawled_at": self.crawled_at,
            "secid": self.secid,
            "date": self.date,
        }

class AnnouncementExporter:
    DEDUPE_SUBSET = ["exchange", "source_id", "announce_date", "title"]
    _instances : dict[str, AnnouncementExporter] = {}

    def __new__(cls, exchange: str):
        assert exchange in ExchangeType , f'{exchange} is not in {ExchangeType.values()}'
        if exchange not in cls._instances:
            cls._instances[exchange] = super().__new__(cls)
            cls._instances[exchange].exchange = exchange
        return cls._instances[exchange]

    @property
    def exchange(self) -> str:
        return self._exchange

    @exchange.setter
    def exchange(self, value: str):
        self._exchange = value

    def export_path(self, date: int) -> Path:
        """``{yyyymmdd}.{SSE|SZSE|BSE}.feather``"""
        return DB.path('crawler' , f'announcement_{self.exchange}' , date)

    @staticmethod
    def receipt_path(date: int) -> Path:
        return PATH.lc_machine / 'announcement_refresh' / f'{date}.json'

    def stamp(self, date: int) -> list[int]:
        try:
            stat = self.export_path(date).stat()
        except FileNotFoundError:
            return []
        return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]

    def _failed_refresh(self, date: int) -> bool:
        """A fresh file from before a failed forced pass is still due for a daily retry."""
        path = self.receipt_path(date)
        try:
            receipt = json.loads(path.read_bytes())
            if receipt['day'] != date or receipt['status'] not in ('started', 'complete', 'incomplete'):
                raise ValueError('Invalid announcement receipt')
            retry = receipt['retry']
            if not isinstance(retry, dict):
                raise ValueError('Invalid announcement retry map')
            if self.exchange not in retry:
                if self.exchange not in receipt['partitions']:
                    raise ValueError('Missing announcement outcome')
                return False
            stamp = retry[self.exchange]
            if not isinstance(stamp, list) or len(stamp) not in (0, 4) or any(type(n) is not int for n in stamp):
                raise ValueError('Invalid announcement retry stamp')
            return stamp == self.stamp(date)
        except FileNotFoundError:
            return False
        except (KeyError, OSError, TypeError, ValueError):
            # A successful daily retry replaces the partition after the damaged receipt.
            # Keep the old evidence and avoid retrying the same repaired day indefinitely.
            Logger.warning(f'Invalid announcement receipt for {date}. Requiring a newer partition.')
            try:
                return self.export_path(date).stat().st_mtime_ns <= path.stat().st_mtime_ns
            except OSError:
                return True

    def temp_attempt_path(self, task_key: str, attempt_id: str) -> Path:
        """Per-attempt temp path used by async race executor."""
        sample = self.export_path(CALENDAR.update_to(key = 'crawler_announcement'))
        temp_dir = sample.parent / "_temp_attempt"
        temp_dir.mkdir(parents=True, exist_ok=True)
        safe = hashlib.md5(attempt_id.encode("utf-8")).hexdigest()[:12]
        return temp_dir / f"{self.exchange}_{task_key}_{safe}.feather"

    def save_temp_attempt(
        self,
        task_key: str,
        attempt_id: str,
        data: pd.DataFrame | list[Announcement] | Announcement | None = None,
    ) -> Path | None:
        """Persist one successful attempt result only."""
        if data is None:
            return None
        if isinstance(data, Announcement):
            df = pd.DataFrame([data.to_dict()])
        elif isinstance(data, list):
            df = pd.DataFrame([ann.to_dict() for ann in data if ann])
        else:
            df = data.reset_index(drop=True)
        if df.empty:
            return None
        df["_attempt_id"] = attempt_id
        df["_attempt_error"] = ""
        path = self.temp_attempt_path(task_key, attempt_id)
        with _PathLock.get(path):
            Save.df(df, path, empty_ok=True , vb_level= 'never')
            CrawlerLogger.stdout(f"Saved temp attempt to {path}")
        return path

    def load_temp_attempt(self, task_key: str, attempt_id: str) -> pd.DataFrame:
        path = self.temp_attempt_path(task_key, attempt_id)
        if not path.exists():
            return pd.DataFrame(columns=Announcement.df_columns() + ["_attempt_id", "_attempt_error"])
        return Load.df(path)

    def cleanup_temp_attempts(self, task_key: str, keep_attempt_id: str | None = None) -> list[Path]:
        sample = self.export_path(CALENDAR.update_to(key = 'crawler_announcement'))
        temp_dir = sample.parent / "_temp_attempt"
        if not temp_dir.exists():
            return []
        prefix = f"{self.exchange}_{task_key}_"
        removed: list[Path] = []
        keep_path = self.temp_attempt_path(task_key, keep_attempt_id) if keep_attempt_id else None
        for path in temp_dir.glob(f"{prefix}*.feather"):
            if keep_path is not None and path == keep_path:
                continue
            path.unlink(missing_ok=True)
            removed.append(path)
        return removed

    def save_data(self, data: pd.DataFrame | list[Announcement] | Announcement, start: int, end: int,
                  *, missing_only: bool = False) -> int:
        """Merge one exchange's announcements and return the number of new unique entries."""
        if isinstance(data, Announcement):
            data = pd.DataFrame([data.to_dict()])
        elif isinstance(data, list):
            data = pd.DataFrame([ann.to_dict() for ann in data if ann])

        df = pd.DataFrame(data)
        if df.empty:
            df = pd.DataFrame(columns=Announcement.df_columns())
        if not df.empty and not (df["exchange"].eq(self.exchange) & df["date"].between(start, end)).fillna(False).all():
            raise ValueError("Announcement rows outside the requested exchange or date range")
        added = 0
        for date in CALENDAR.range(start, end , 'cd'):
            df_date = df.query("date == @date").reset_index(drop=True)
            path = self.export_path(date)
            with _PathLock.get(path), output_lock(path):
                if missing_only and self.should_skip_download(date, date):
                    continue
                old = Load.df(path)
                if not old.empty:
                    old = old.drop_duplicates(subset=self.DEDUPE_SUBSET, keep='last', ignore_index=True)
                if df_date.empty and not old.empty:
                    df_date = old
                elif not old.empty:
                    df_date = pd.concat([old, df_date], ignore_index=True).drop_duplicates(
                        subset=self.DEDUPE_SUBSET, keep="last", ignore_index=True
                    )
                elif not df_date.empty:
                    df_date = df_date.drop_duplicates(subset=self.DEDUPE_SUBSET, keep='last', ignore_index=True)
                if not Save.df(df_date, path, empty_ok=True):
                    raise OSError(f"Announcement publication failed for {self.exchange}/{date}")
                added += len(df_date) - len(old)
        return added

    def should_skip_download(self, start: int, end: int, *, redownload: bool = False,) -> bool:
        """Reuse today's download and confirm yesterday once after Beijing midnight."""
        if redownload:
            return False

        today = CALENDAR.today()
        yesterday = CALENDAR.cd(today, -1)
        midnight = CALENDAR.clock(today)
        for date in CALENDAR.range(start, end, 'cd'):
            path = self.export_path(date)
            if not path.is_file() or (date >= yesterday and CALENDAR.get_modified_time(path) < midnight):
                return False
            if date >= yesterday and self._failed_refresh(date):
                return False
        return True

def sse_parse_groups(groups: list[Any]) -> list[Announcement]:
    rows: list[Announcement] = []
    for g in groups:
        if isinstance(g, list):
            rows.extend([Announcement.from_sse(item) for item in g if isinstance(item, dict)])
        elif isinstance(g, dict):
            rows.append(Announcement.from_sse(g))
    return rows


def bse_query_body(page: int, start: int, end: int) -> str:
    """Same as the form encoding on the official website (disclosureType[]=5 ...)."""
    from urllib.parse import urlencode
    need_fields = [
        "companyCd",
        "companyName",
        "disclosureTitle",
        "disclosurePostTitle",
        "destFilePath",
        "publishDate",
        "xxfcbj",
        "destFilePath",
        "fileExt",
        "xxzrlx",
        "disclosureType",
        "disclosureSubType",
    ]
    pairs: list[tuple[str, str]] = [
        ("disclosureType[]", "5"),
        ("disclosureSubtype[]", ""),
        ("page", str(page)),
        ("companyCd", ""),
        ("isNewThree", "1"),
        ("startTime", datetime.strptime(str(start), "%Y%m%d").date().isoformat()),
        ("endTime", datetime.strptime(str(end), "%Y%m%d").date().isoformat()),
        ("keyword", ""),
        ("xxfcbj[]", "2"),
        ("sortfield", "xxssdq"),
        ("sorttype", "asc"),
    ]
    for f in need_fields:
        pairs.append(("needFields[]", f))
    return urlencode(pairs, doseq=True)
