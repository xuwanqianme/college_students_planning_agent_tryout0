"""Weather tool: dataset archive for 2021-2023 replay, Open-Meteo for live dates.

Only D-1 daily weather and D 09:00 hourly weather are exposed to the model.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from .errors import ToolError

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "weather_cache"
DEFAULT_COORDS = {
    "Charlottesville": (38.0293, -78.4767),
    "Beijing": (39.9042, 116.4074),
    "Shanghai": (31.2304, 121.4737),
    "Shenzhen": (22.5431, 114.0579),
    "Guangzhou": (23.1291, 113.2644),
    "Hangzhou": (30.2741, 120.1551),
    "Nanjing": (32.0603, 118.7969),
    "Wuhan": (30.5928, 114.3055),
    "Chengdu": (30.5728, 104.0668),
    "Xi'an": (34.3416, 108.9398),
}


def _http_json(url: str, timeout: int = 20) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (energy-agent-course-project)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _cache_path(city: str, target: date) -> Path:
    safe = "".join(ch for ch in city if ch.isalnum() or ch in "-_") or "city"
    return CACHE_DIR / f"weather_{safe}_{target.isoformat()}.json"


def _load_cache(path: Path) -> dict[str, Any] | None:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None
    return None


def _coords(city: str, cfg: dict[str, Any] | None = None) -> tuple[float, float]:
    coords = dict(DEFAULT_COORDS)
    if cfg:
        for k, v in (cfg.get("city_coords") or {}).items():
            coords[k] = tuple(v)
    if city in coords:
        return coords[city]
    # geocoding fallback
    try:
        q = urllib.parse.urlencode({"name": city, "count": 1, "language": "zh", "format": "json"})
        data = _http_json(f"https://geocoding-api.open-meteo.com/v1/search?{q}", timeout=15)
        res = (data.get("results") or [None])[0]
        if res:
            return float(res["latitude"]), float(res["longitude"])
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"无法解析城市「{city}」的经纬度：{exc}", code="weather_geocode_failed", retryable=True)
    raise ToolError(f"未配置城市「{city}」的经纬度，且地理编码无结果。", code="weather_city_unknown")


def _weather_summary(daily_prev: dict[str, Any] | None, hourly_09: dict[str, Any] | None) -> str:
    parts = []
    if hourly_09:
        parts.append(
            f"目标日09:00 气温 {hourly_09.get('temp_c', 'NA')}°C、体感 {hourly_09.get('apparent_c', 'NA')}°C、"
            f"降水 {hourly_09.get('precip_mm', 'NA')}mm、风速 {hourly_09.get('wind_kmh', 'NA')}km/h、"
            f"湿度 {hourly_09.get('humidity', 'NA')}%、云量 {hourly_09.get('cloud', 'NA')}%、天气码 {hourly_09.get('weather_code', 'NA')}"
        )
    if daily_prev:
        parts.append(
            f"前一日均温 {daily_prev.get('temp_mean_c', 'NA')}°C（{daily_prev.get('temp_min_c', 'NA')}–{daily_prev.get('temp_max_c', 'NA')}°C）、"
            f"降水 {daily_prev.get('precip_mm', 'NA')}mm、最大风速 {daily_prev.get('wind_max_kmh', 'NA')}km/h"
        )
    return "；".join(parts) if parts else "天气数据不可用"


def _dataset_weather(obs: dict[str, Any], target: date, city: str) -> dict[str, Any] | None:
    wd = obs["weather_daily"]
    wh = obs["weather_hourly"]
    if wd.empty or wh.empty:
        return None
    target_ts = target.strftime("%Y-%m-%d")
    prev_ts = (target - timedelta(days=1)).strftime("%Y-%m-%d")
    if target_ts < str(wd["date"].min().date()) or target_ts > str(wd["date"].max().date()):
        return None
    drow = wd[wd["date"] == target_ts]
    hrow = wh[wh["time"] == f"{target_ts} 09:00:00"]
    if hrow.empty:
        hrow = wh[(wh["time"].dt.date.astype(str) == target_ts) & (wh["time"].dt.hour == 9)]
    dprev = wd[wd["date"] == prev_ts]
    daily_prev = None
    if not dprev.empty:
        r = dprev.iloc[0]
        daily_prev = {
            "temp_mean_c": round(float(r["temp_mean_c"]), 2),
            "temp_max_c": round(float(r["temp_max_c"]), 2),
            "temp_min_c": round(float(r["temp_min_c"]), 2),
            "apparent_mean_c": round(float(r["apparent_mean_c"]), 2),
            "precip_mm": round(float(r["precip_mm"]), 2),
            "wind_max_kmh": round(float(r["wind_max_kmh"]), 2),
            "humidity_mean": round(float(r["humidity_mean"]), 1),
            "cloud_mean": round(float(r["cloud_mean"]), 1),
            "weather_code_daily": int(r["weather_code_daily"]),
        }
    hourly_09 = None
    if not hrow.empty:
        r = hrow.iloc[0]
        hourly_09 = {
            "temp_c": round(float(r["temp_c"]), 2),
            "apparent_c": round(float(r["apparent_c"]), 2),
            "precip_mm": round(float(r["precip_mm"]), 2),
            "wind_kmh": round(float(r["wind_kmh"]), 2),
            "humidity": round(float(r["humidity"]), 1),
            "cloud": round(float(r["cloud"]), 1),
            "weather_code": int(r["weather_code"]),
        }
    if daily_prev is None or hourly_09 is None:
        return None
    return {
        "city": city,
        "target_date": target_ts,
        "source": "Human Rhythms Additional_Data/Weather (Open-Meteo archive; CC BY)",
        "source_type": "dataset_archive",
        "units": {"temperature": "°C", "precipitation": "mm", "wind": "km/h", "humidity": "%", "cloud": "%"},
        "daily_prev": daily_prev,
        "hourly_09": hourly_09,
        "summary": _weather_summary(daily_prev, hourly_09),
    }


def _live_weather(city: str, target: date, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    lat, lon = _coords(city, cfg)
    today = date.today()
    timeout = int((cfg or {}).get("timeout_sec", 20))
    # Forecast API can cover recent past (past_days) and future; archive for older dates.
    if target >= today - timedelta(days=5):
        params = {
            "latitude": lat,
            "longitude": lon,
            "timezone": "auto",
            "past_days": 2,
            "forecast_days": int((cfg or {}).get("forecast_days", 16)),
            "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min,apparent_temperature_mean,precipitation_sum,wind_speed_10m_max,relative_humidity_2m_mean,cloud_cover_mean,weather_code",
            "hourly": "temperature_2m,apparent_temperature,precipitation,wind_speed_10m,relative_humidity_2m,cloud_cover,weather_code",
        }
        url = "https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(params)
        source = "Open-Meteo forecast API"
    else:
        params = {
            "latitude": lat,
            "longitude": lon,
            "timezone": "auto",
            "start_date": (target - timedelta(days=1)).isoformat(),
            "end_date": target.isoformat(),
            "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min,apparent_temperature_mean,precipitation_sum,wind_speed_10m_max,relative_humidity_2m_mean,cloud_cover_mean,weather_code",
            "hourly": "temperature_2m,apparent_temperature,precipitation,wind_speed_10m,relative_humidity_2m,cloud_cover,weather_code",
        }
        url = "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(params)
        source = "Open-Meteo historical archive API"
    try:
        data = _http_json(url, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"天气服务请求失败：{exc}", code="weather_network_failed", retryable=True)

    target_s = target.isoformat()
    prev_s = (target - timedelta(days=1)).isoformat()
    daily = data.get("daily") or {}
    hourly = data.get("hourly") or {}
    dtimes = daily.get("time") or []
    daily_prev = None
    if prev_s in dtimes:
        i = dtimes.index(prev_s)
        def dval(key: str, default: float = 0.0) -> float:
            arr = daily.get(key) or []
            v = arr[i] if i < len(arr) and arr[i] is not None else default
            return round(float(v), 2)

        daily_prev = {
            "temp_mean_c": dval("temperature_2m_mean"),
            "temp_max_c": dval("temperature_2m_max"),
            "temp_min_c": dval("temperature_2m_min"),
            "apparent_mean_c": dval("apparent_temperature_mean"),
            "precip_mm": dval("precipitation_sum"),
            "wind_max_kmh": dval("wind_speed_10m_max"),
            "humidity_mean": dval("relative_humidity_2m_mean"),
            "cloud_mean": dval("cloud_cover_mean"),
            "weather_code_daily": int(dval("weather_code")),
        }
    htimes = hourly.get("time") or []
    target_h = f"{target_s}T09:00"
    hourly_09 = None
    if target_h in htimes:
        j = htimes.index(target_h)
        def hval(key: str, default: float = 0.0) -> float:
            arr = hourly.get(key) or []
            v = arr[j] if j < len(arr) and arr[j] is not None else default
            return round(float(v), 2)

        hourly_09 = {
            "temp_c": hval("temperature_2m"),
            "apparent_c": hval("apparent_temperature"),
            "precip_mm": hval("precipitation"),
            "wind_kmh": hval("wind_speed_10m"),
            "humidity": hval("relative_humidity_2m"),
            "cloud": hval("cloud_cover"),
            "weather_code": int(hval("weather_code")),
        }
    if daily_prev is None or hourly_09 is None:
        raise ToolError(
            f"天气服务未返回 {target_s} 所需的前一日日级或当日09:00小时数据（可能超出预报范围）。",
            code="weather_data_incomplete",
        )
    return {
        "city": city,
        "target_date": target_s,
        "source": source,
        "source_type": "live_api",
        "units": {"temperature": "°C", "precipitation": "mm", "wind": "km/h", "humidity": "%", "cloud": "%"},
        "daily_prev": daily_prev,
        "hourly_09": hourly_09,
        "summary": _weather_summary(daily_prev, hourly_09),
    }


def get_weather(
    city: str,
    target_date: str,
    obs: dict[str, Any] | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return D-1 daily and D 09:00 weather, with dataset-first replay and live fallback."""
    try:
        target = date.fromisoformat(str(target_date)[:10])
    except Exception:  # noqa: BLE001
        raise ToolError("target_date 必须是 YYYY-MM-DD", code="invalid_date")
    city = (city or "Charlottesville").strip()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = _cache_path(city, target)
    result = None
    if obs is not None:
        result = _dataset_weather(obs, target, city)
        if result and city not in ("Charlottesville", "夏洛茨维尔"):
            result["warning"] = "模型训练数据为弗吉尼亚大学所在地天气；城市参数仅作展示，模型天气特征仍使用数据集天气。"
    if result is None:
        cached = _load_cache(cache_file)
        if cached is not None:
            result = cached
            result["cache_hit"] = True
        else:
            result = _live_weather(city, target, cfg)
            result["cache_hit"] = False
    # persist cache for predict_state(weather_ref)
    if not cache_file.exists() or result.get("source_type") == "live_api":
        cache_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["weather_ref"] = cache_file.stem
    result["cache_path"] = str(cache_file)
    result["fetched_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    return result
