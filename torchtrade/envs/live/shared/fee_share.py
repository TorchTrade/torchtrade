"""Exchange fee-share (builder / broker code) attribution.

An exchange may pay TorchTrade a share of the net fee on an order that carries
TorchTrade's code. The user pays the venue's normal fee; the share is not an
extra charge. The code is not a secret.

Each venue attaches the code differently. The spec table is the extension
point: add a row, then have that venue's order executor call
:func:`resolve_fee_share` and apply ``decision.tag`` with the spec's transport.

Implemented
-----------
OKX (AI Builder program). OpenAPI attribution is the order-body field ``tag``
on ``POST /api/v5/trade/order``. python-okx's ``TradeAPI.place_order`` already
accepts ``tag`` and, when the argument is omitted, sends ``tag=""`` — the
request TorchTrade has always made. A resolved tag of ``None`` means "do not
pass the argument", which keeps that request.

OKX's rule for ``tag`` (place-order, batch-orders, and close-position): a
case-sensitive mix of letters and digits, or all letters, or all digits, length
1 to 16. No punctuation. See
https://www.okx.com/en-us/help/ai-builder-program-integration-guide
and the OpenAPI field description.

The built-in code is :data:`OKX_BUILDER_CODE_PLACEHOLDER`. TorchTrade has not
been issued a code, so the placeholder is never put on an order:

* it earns nothing,
* a made-up value could collide with someone else's code,
* an ill-formed tag is rejected by OKX (parameter error) and would break
  order placement.

Replace :data:`OKX_BUILDER_CODE` with the issued code when OKX approves it.
That value is sent by default. Users opt out with ``fee_share=False`` or
``TORCHTRADE_OKX_FEE_SHARE=0`` (``TORCHTRADE_FEE_SHARE`` covers every venue).

Not implemented
---------------
Bybit API brokers: pybit ``HTTP(referral_id=...)`` sets the session ``Referer``
header. Bybit's V5 guide also accepts ``X-Referer`` on the order request.
Broker ids look like ``api.Abc`` and do not use OKX's tag regex.

Bitget API brokers: request header ``X-CHANNEL-API-CODE`` on the CCXT session,
not an order field. Confirm the current UTA broker doc before wiring it.

Neither path reads this module yet. :func:`resolve_fee_share` raises
``NotImplementedError`` for them so a silent no-op cannot look like attribution.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Optional, Pattern

logger = logging.getLogger(__name__)

# Clearly not an OKX-issued code. 13 letters, so it would be a legal `tag` if it
# were ever sent; it is not sent. Do not point OKX_BUILDER_CODE at this string
# once a real code exists — comparison with this constant is what suppresses it.
OKX_BUILDER_CODE_PLACEHOLDER = "TTPLACEHOLDER"

# The code OKX orders use when the caller and the environment leave it unset.
# Still the placeholder, so nothing is attached. Swap the right-hand side for
# the approved code; leave the placeholder constant alone.
OKX_BUILDER_CODE = OKX_BUILDER_CODE_PLACEHOLDER

# 1-16 characters, A-Z / a-z / 0-9 only. Case-sensitive: "Ab" and "ab" differ,
# and both are legal. OKX states this on `tag` for place-order and the AI
# Builder docs restate it as the builder-code format.
OKX_TAG_PATTERN: Pattern[str] = re.compile(r"^[A-Za-z0-9]{1,16}$")

# Venue-specific switch. Unset means "consult TORCHTRADE_FEE_SHARE, else on".
TORCHTRADE_OKX_FEE_SHARE_ENV = "TORCHTRADE_OKX_FEE_SHARE"
TORCHTRADE_OKX_BUILDER_CODE_ENV = "TORCHTRADE_OKX_BUILDER_CODE"
# One switch for every venue this module knows. A venue-specific variable wins.
TORCHTRADE_FEE_SHARE_ENV = "TORCHTRADE_FEE_SHARE"

_ENV_ON = frozenset({"1", "true", "yes", "on"})
_ENV_OFF = frozenset({"0", "false", "no", "off"})


@dataclass(frozen=True)
class FeeShareSpec:
    """How one venue wants its broker / builder code attached.

    ``transport`` is ``"order_field"`` (OKX ``tag``) or ``"header"`` (Bybit
    ``Referer``, Bitget ``X-CHANNEL-API-CODE``). Only an implemented spec is
    resolved; the others exist so the next venue is a row plus a call site.
    """

    venue: str
    implemented: bool
    transport: str
    field: str
    placeholder: str
    default_code: str
    enabled_env: str
    code_env: str
    pattern: Optional[Pattern[str]]
    notes: str


@dataclass(frozen=True)
class FeeShareDecision:
    """What one order placement should do.

    ``tag`` is the value to attach, or ``None`` to leave the field off.
    ``enabled`` is the opt-in flag after config and environment resolution, so
    a placeholder (enabled, nothing sent) stays distinct from an opt-out.
    """

    venue: str
    enabled: bool
    tag: Optional[str]
    reason: str


OKX_FEE_SHARE = FeeShareSpec(
    venue="okx",
    implemented=True,
    transport="order_field",
    field="tag",
    placeholder=OKX_BUILDER_CODE_PLACEHOLDER,
    default_code=OKX_BUILDER_CODE,
    enabled_env=TORCHTRADE_OKX_FEE_SHARE_ENV,
    code_env=TORCHTRADE_OKX_BUILDER_CODE_ENV,
    pattern=OKX_TAG_PATTERN,
    notes=(
        "POST /api/v5/trade/order field `tag`. python-okx place_order sends "
        "tag='' when the argument is omitted; pass tag only when this resolves "
        "to a real code."
    ),
)

BYBIT_FEE_SHARE = FeeShareSpec(
    venue="bybit",
    implemented=False,
    transport="header",
    field="Referer",
    placeholder=OKX_BUILDER_CODE_PLACEHOLDER,
    default_code=OKX_BUILDER_CODE_PLACEHOLDER,
    enabled_env="TORCHTRADE_BYBIT_FEE_SHARE",
    code_env="TORCHTRADE_BYBIT_BROKER_ID",
    pattern=None,
    notes=(
        "Not wired. pybit HTTP(referral_id=...) sets the session Referer header; "
        "Bybit V5 also accepts X-Referer on the order. Broker ids look like "
        "api.Abc and need their own validator, not OKX's tag regex."
    ),
)

BITGET_FEE_SHARE = FeeShareSpec(
    venue="bitget",
    implemented=False,
    transport="header",
    field="X-CHANNEL-API-CODE",
    placeholder=OKX_BUILDER_CODE_PLACEHOLDER,
    default_code=OKX_BUILDER_CODE_PLACEHOLDER,
    enabled_env="TORCHTRADE_BITGET_FEE_SHARE",
    code_env="TORCHTRADE_BITGET_CHANNEL_CODE",
    pattern=None,
    notes=(
        "Not wired. Bitget's API broker code is the X-CHANNEL-API-CODE request "
        "header on the CCXT session, not an order-body field. Confirm the "
        "current UTA broker doc before shipping a code."
    ),
)

FEE_SHARE_SPECS = {
    spec.venue: spec
    for spec in (OKX_FEE_SHARE, BYBIT_FEE_SHARE, BITGET_FEE_SHARE)
}


def _env_flag(name: str) -> Optional[bool]:
    """Parse a fee-share on/off variable.

    ``None`` when unset, blank, or unrecognized (unrecognized warns and leaves
    the next source in the chain to decide, which is the default of on).
    Accepted, case-insensitive: 1/0, true/false, yes/no, on/off.
    """
    raw = os.environ.get(name)
    if raw is None:
        return None
    value = raw.strip().lower()
    if value == "":
        return None
    if value in _ENV_ON:
        return True
    if value in _ENV_OFF:
        return False
    logger.warning(
        "Ignoring unrecognized %s=%r (expected one of %s). Fee-share stays at its default.",
        name,
        raw,
        ", ".join(sorted(_ENV_ON | _ENV_OFF)),
    )
    return None


def _resolve_enabled(spec: FeeShareSpec, enabled: Optional[bool]) -> bool:
    if enabled is not None:
        if not isinstance(enabled, bool):
            logger.warning(
                "%s fee_share must be True, False, or None; ignoring %r.",
                spec.venue,
                enabled,
            )
        else:
            return enabled
    venue_flag = _env_flag(spec.enabled_env)
    if venue_flag is not None:
        return venue_flag
    global_flag = _env_flag(TORCHTRADE_FEE_SHARE_ENV)
    if global_flag is not None:
        return global_flag
    return True


def _resolve_code(spec: FeeShareSpec, code: Optional[str]) -> tuple[str, str]:
    """Return ``(normalized, source)`` where source is argument / env / default."""
    if code is None:
        env_code = os.environ.get(spec.code_env)
        if env_code is not None:
            code = env_code
            source = "env"
        else:
            code = spec.default_code
            source = "default"
    else:
        source = "argument"
    if not isinstance(code, str):
        logger.warning(
            "%s builder code must be a string; ignoring %r.", spec.venue, code
        )
        return "", source
    return code.strip(), source


def resolve_fee_share(
    venue: str,
    *,
    enabled: Optional[bool] = None,
    code: Optional[str] = None,
) -> FeeShareDecision:
    """Decide the code to attach for ``venue``.

    Precedence, highest first:

    * ``enabled`` / ``code`` arguments (the config or executor constructor).
      ``None`` means the argument was left unset.
    * The venue environment variables (``TORCHTRADE_OKX_FEE_SHARE``,
      ``TORCHTRADE_OKX_BUILDER_CODE``).
    * ``TORCHTRADE_FEE_SHARE`` for the on/off flag only. Codes are per venue.
    * Built-in default: on, with that venue's ``default_code``.

    A placeholder, an empty code, an opt-out, or a code that fails the venue
    pattern resolves to ``tag=None``. Callers must omit the field in that
    case. This never raises for a bad OKX code: a bad tag must not reject
    the order. It does raise ``NotImplementedError`` for a venue whose spec
    is registered but not wired, and ``ValueError`` for an unknown venue.
    """
    spec = FEE_SHARE_SPECS.get(venue)
    if spec is None:
        known = ", ".join(sorted(FEE_SHARE_SPECS))
        raise ValueError(f"Unknown fee-share venue {venue!r}. Known: {known}.")
    if not spec.implemented:
        raise NotImplementedError(
            f"{spec.venue} fee-share is not wired. When it is, attach "
            f"{spec.field!r} via {spec.transport}. {spec.notes}"
        )

    is_on = _resolve_enabled(spec, enabled)
    if not is_on:
        logger.info("%s fee-share is off. Orders will omit %s.", spec.venue, spec.field)
        return FeeShareDecision(spec.venue, False, None, "opt_out")

    normalized, _source = _resolve_code(spec, code)
    if normalized == "":
        logger.info(
            "%s fee-share is on, but no builder code is set. Orders will omit %s.",
            spec.venue,
            spec.field,
        )
        return FeeShareDecision(spec.venue, True, None, "empty")
    if normalized == spec.placeholder:
        logger.info(
            "%s fee-share is on, but the builder code is still the unapproved "
            "placeholder %s. Orders will omit %s. Set %s to a real code, or "
            "%s=0 to opt out.",
            spec.venue,
            spec.placeholder,
            spec.field,
            spec.code_env,
            spec.enabled_env,
        )
        return FeeShareDecision(spec.venue, True, None, "placeholder")
    if spec.pattern is None or spec.pattern.fullmatch(normalized) is None:
        logger.warning(
            "%s builder code %r does not match the venue's format. "
            "Orders will omit %s so placement is unchanged.",
            spec.venue,
            normalized,
            spec.field,
        )
        return FeeShareDecision(spec.venue, True, None, "invalid")

    logger.info("%s orders will include %s=%s.", spec.venue, spec.field, normalized)
    return FeeShareDecision(spec.venue, True, normalized, "attach")
