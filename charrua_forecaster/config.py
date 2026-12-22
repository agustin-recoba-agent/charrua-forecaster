"""Settings read from environment variables, with the defaults the bot runs on."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


def _list(value: str | None, default: str) -> tuple[str, ...]:
    raw = value or default  # an unset repository variable arrives as an empty string
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _float(env: Mapping[str, str], key: str, default: float) -> float:
    value = env.get(key)
    return float(value) if value not in (None, "") else default


# Defaults that differ by platform. Crucible scores every bin with an unadjusted log score, so one
# near-empty bin out of up to 2,000 can cost more than a whole good forecast earns; a uniform floor
# caps that loss. AskNews archive calls and the frontier model are kept for Metaculus tournaments.
PROFILES = {
    "metaculus": {
        "tournaments": ("fall-futureeval-2026", "minibench"),
        "full_pipeline_tournaments": ("fall-futureeval-2026", "minibench"),
        "uniform_floor": 0.0,
    },
    "crucible": {
        "tournaments": ("series-2",),
        "full_pipeline_tournaments": (),
        "uniform_floor": 0.10,
    },
}


@dataclass(frozen=True)
class Settings:
    platform: str = "metaculus"
    metaculus_token: str = ""
    crucible_token: str = ""
    tournaments: tuple[str, ...] = PROFILES["metaculus"]["tournaments"]
    # Tournaments that get the frontier model and the AskNews archive search.
    full_pipeline_tournaments: tuple[str, ...] = PROFILES["metaculus"]["full_pipeline_tournaments"]
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    openrouter_api_key: str = ""
    frontier_model: str = "anthropic/claude-opus-5.5"
    frontier_max_tokens: int = 6000
    # The frontier model is skipped once the key's remaining credit falls below this.
    frontier_reserve_usd: float = 5.0
    asknews_client_id: str = ""
    asknews_secret: str = ""
    fred_api_key: str = ""
    binary_clamp: tuple[float, float] = (0.03, 0.97)
    mc_floor: float = 0.01
    # A binary or option spread above this adds two more Flash runs.
    disagreement_threshold: float = 0.30
    tail_widening: float = 1.25
    # Share of each scale forecast spread evenly over every bin.
    uniform_floor: float = 0.0
    # Questions closing sooner than this are skipped: the run cannot finish in time.
    min_minutes_before_close: float = 8.0
    # A question open this long without a forecast counts as missed by the watchdog.
    missed_after_hours: float = 2.0

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Settings:
        base = cls()
        platform = env.get("PLATFORM") or base.platform
        if platform not in PROFILES:
            raise ValueError(f"PLATFORM must be one of {sorted(PROFILES)}, not {platform!r}")
        profile = PROFILES[platform]
        return cls(
            platform=platform,
            metaculus_token=env.get("METACULUS_TOKEN", ""),
            crucible_token=env.get("CRUCIBLE_TOKEN", ""),
            tournaments=_list(env.get("TOURNAMENTS"), ",".join(profile["tournaments"])),
            full_pipeline_tournaments=_list(
                env.get("FULL_PIPELINE_TOURNAMENTS"), ",".join(profile["full_pipeline_tournaments"])
            ),
            uniform_floor=_float(env, "UNIFORM_FLOOR", profile["uniform_floor"]),
            gemini_api_key=env.get("GEMINI_API_KEY", ""),
            gemini_model=env.get("GEMINI_MODEL") or base.gemini_model,
            openrouter_api_key=env.get("OPENROUTER_API_KEY", ""),
            frontier_model=env.get("FRONTIER_MODEL") or base.frontier_model,
            frontier_max_tokens=int(_float(env, "FRONTIER_MAX_TOKENS", base.frontier_max_tokens)),
            frontier_reserve_usd=_float(env, "FRONTIER_RESERVE_USD", base.frontier_reserve_usd),
            asknews_client_id=env.get("ASKNEWS_CLIENT_ID", ""),
            asknews_secret=env.get("ASKNEWS_SECRET", ""),
            fred_api_key=env.get("FRED_API_KEY", ""),
        )
