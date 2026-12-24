"""Settings read from environment variables, with the defaults the bot runs on."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


def _list(value: str | None, default: str) -> tuple[str, ...]:
    raw = value or default  # an unset repository variable arrives as an empty string
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _fallbacks(value: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    """The fallback model list; unset keeps the default and `none` turns the fallbacks off."""
    if not value:
        return default
    return () if value.strip().lower() == "none" else _list(value, "")


def _web_search(value: str | None, default: str) -> str:
    choice = (value or default).strip().lower()  # an unset repository variable arrives as an empty string
    if choice not in ("searxng", "gemini", "off"):
        raise ValueError(f"WEB_SEARCH must be searxng, gemini or off, not {value!r}")
    return choice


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
    # Tried in order when the model above has no quota left or is overloaded. Free-tier quotas are per
    # model (20 requests a day on gemini-3.6-flash), so each model added is more capacity.
    gemini_fallback_models: tuple[str, ...] = (
        "gemini-3.7-flash",
        "gemini-3.8-flash",
        "gemini-3.5-flash",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
        "gemini-3.5-flash-lite",
    )
    openrouter_api_key: str = ""
    frontier_model: str = "anthropic/claude-opus-5.5"
    frontier_max_tokens: int = 6000
    # The frontier model is skipped once the key's remaining credit falls below this.
    frontier_reserve_usd: float = 5.0
    asknews_client_id: str = ""
    asknews_secret: str = ""
    fred_api_key: str = ""
    binary_clamp: tuple[float, float] = (0.03, 0.97)
    # Weight of the model mean on a binary question; the rest goes to 50%. 0.6 was fitted on the tuning part of
    # the 2026-12 backtest and scored better than 1.0 on its holdout (see the README).
    binary_shrink: float = 0.6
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
    # Gemini requests per minute this bot sends. The free tier does not publish its limit per model.
    gemini_rpm: float = 10.0
    # Seconds one Gemini HTTP call may take, and how long one call may spend retrying. Backtests on a
    # busy model raise both; the live bot keeps the defaults.
    gemini_timeout: float = 120.0
    gemini_retry_budget: float = 150.0
    # Grounded Gemini calls per run, shared by every question. The free tier has none, so this only
    # matters on a key that does.
    search_budget: int = 10
    # Where live web search comes from: "searxng" (a container started on the first question), "gemini"
    # (grounded Gemini calls; needs a key with grounding quota) or "off".
    web_search: str = "searxng"
    # An already running SearXNG to use instead of starting a container.
    searxng_url: str = ""
    # A run stops starting new questions after this long, so it ends before the workflow timeout.
    run_budget_minutes: float = 35.0
    # A question that closes within this many minutes gets a neutral prior if every model run fails;
    # with more time left it waits for the next run instead of locking in a weak forecast.
    fallback_minutes: float = 90.0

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
            gemini_fallback_models=_fallbacks(env.get("GEMINI_FALLBACK_MODELS"), base.gemini_fallback_models),
            openrouter_api_key=env.get("OPENROUTER_API_KEY", ""),
            frontier_model=env.get("FRONTIER_MODEL") or base.frontier_model,
            frontier_max_tokens=int(_float(env, "FRONTIER_MAX_TOKENS", base.frontier_max_tokens)),
            frontier_reserve_usd=_float(env, "FRONTIER_RESERVE_USD", base.frontier_reserve_usd),
            asknews_client_id=env.get("ASKNEWS_CLIENT_ID", ""),
            asknews_secret=env.get("ASKNEWS_SECRET", ""),
            fred_api_key=env.get("FRED_API_KEY", ""),
            binary_shrink=_float(env, "BINARY_SHRINK", base.binary_shrink),
            gemini_rpm=_float(env, "GEMINI_RPM", base.gemini_rpm),
            gemini_timeout=_float(env, "GEMINI_TIMEOUT", base.gemini_timeout),
            gemini_retry_budget=_float(env, "GEMINI_RETRY_BUDGET", base.gemini_retry_budget),
            search_budget=int(_float(env, "SEARCH_BUDGET", base.search_budget)),
            web_search=_web_search(env.get("WEB_SEARCH"), base.web_search),
            searxng_url=env.get("SEARXNG_URL", ""),
            run_budget_minutes=_float(env, "RUN_BUDGET_MINUTES", base.run_budget_minutes),
            fallback_minutes=_float(env, "FALLBACK_MINUTES", base.fallback_minutes),
        )
