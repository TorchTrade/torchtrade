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
That value is sent by default. Users opt out with ``fee_share=False`` (or
``0`` / ``"false"`` / ``"no"`` / ``"off"``) or ``TORCHTRADE_OKX_FEE_SHARE=0``
(``TORCHTRADE_FEE_SHARE`` covers every venue). An explicit ``fee_share=True``
in code overrides an opt-out environment variable. Anything else raises
:class:`FeeShareFlagError` instead of leaving attribution on.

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
# The comparison is case-insensitive, so "ttplaceholder" is suppressed too.
OKX_BUILDER_CODE_PLACEHOLDER = "TTPLACEHOLDER"

# Not issued, and not OKX's sentinel. Bybit and Bitget are not wired, so these
# values are never attached. They stay distinct so a later venue cannot inherit
# OKX's placeholder by accident.
BYBIT_BROKER_ID_PLACEHOLDER = "TTBYBITPLACEHOLDER"
BITGET_CHANNEL_CODE_PLACEHOLDER = "TTBITGETPLACEHOLDER"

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

_FLAG_ON = frozenset({"1", "true", "yes", "on"})
_FLAG_OFF = frozenset({"0", "false", "no", "off"})

# First real (non-placeholder) code stamped onto an order logs the opt-out
# once per process. Later orders stay quiet.
_real_code_announced = False


class FeeShareFlagError(ValueError):
    """``fee_share`` or its environment variable was not a recognized on/off value.

    Raised instead of leaving fee-share on. A typo must not silently attribute
    orders.
    """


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
    placeholder=BYBIT_BROKER_ID_PLACEHOLDER,
    default_code=BYBIT_BROKER_ID_PLACEHOLDER,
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
    placeholder=BITGET_CHANNEL_CODE_PLACEHOLDER,
    default_code=BITGET_CHANNEL_CODE_PLACEHOLDER,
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


def _flag_error(source: str, value: object) -> FeeShareFlagError:
    accepted = "1, 0, true, false, yes, no, on, off"
    blank = isinstance(value, str) and value.strip() == ""
    # A present-but-empty variable (TORCHTRADE_OKX_FEE_SHARE=) is not "unset"
    # and it is not an opt-out. Name that case so the message is not just
    # "unrecognized".
    blank_note = (
        f" A blank value such as {source}= is invalid."
        if blank else ""
    )
    return FeeShareFlagError(
        f"Unrecognized fee-share switch {source}={value!r}.{blank_note} "
        f"Expected {accepted} (case-insensitive, surrounding whitespace ignored), "
        f"or the booleans True/False and the integers 1/0. "
        f"A blank value is invalid. "
        f"Refusing to continue, so fee-share cannot stay on by accident."
    )


def parse_fee_share_flag(value: object, *, source: str) -> bool:
    """Coerce one fee-share switch. ``None`` is not a value here; callers treat it as unset.

    Off: ``False``, ``0``, ``"0"``, ``"false"``, ``"no"``, ``"off"``.
    On: ``True``, ``1``, ``"1"``, ``"true"``, ``"yes"``, ``"on"``.
    Strings are stripped and compared case-insensitively.
    Anything else raises :class:`FeeShareFlagError`.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        if value == 0:
            return False
        if value == 1:
            return True
        raise _flag_error(source, value)
    if isinstance(value, str):
        token = value.strip().lower()
        if token in _FLAG_ON:
            return True
        if token in _FLAG_OFF:
            return False
        raise _flag_error(source, value)
    raise _flag_error(source, value)


def _env_flag(name: str) -> Optional[bool]:
    """Parse a fee-share on/off variable.

    ``None`` only when the variable is absent. A present value, including a
    blank one, is parsed with :func:`parse_fee_share_flag`. An unrecognized
    value raises. It does not fall through to a later switch or to the default.
    """
    if name not in os.environ:
        return None
    return parse_fee_share_flag(os.environ[name], source=name)


def _resolve_enabled(spec: FeeShareSpec, enabled: object) -> bool:
    if enabled is not None:
        return parse_fee_share_flag(enabled, source=f"{spec.venue} fee_share")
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

    A placeholder (matched case-insensitively), an empty code, an opt-out, or
    a code that fails the venue pattern resolves to ``tag=None``. Callers must
    omit the field in that case. A bad OKX *code* does not raise: a bad tag
    must not reject the order. An unrecognized ``enabled`` value or fee-share
    environment variable does raise :class:`FeeShareFlagError`, before any
    order is sent. ``NotImplementedError`` is raised for a venue whose spec is
    registered but not wired, and ``ValueError`` for an unknown venue.

    An explicit ``enabled=True`` (or another on-value) overrides an opt-out
    environment variable. ``enabled=None`` leaves the variable in charge.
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
    if normalized.casefold() == spec.placeholder.casefold():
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
            "%s builder code does not match the venue's format (%s). "
            "Orders will omit %s so placement is unchanged.",
            spec.venue,
            _redacted_code(normalized),
            spec.field,
        )
        return FeeShareDecision(spec.venue, True, None, "invalid")

    logger.info("%s orders will include %s=%s.", spec.venue, spec.field, normalized)
    return FeeShareDecision(spec.venue, True, normalized, "attach")


def _redacted_code(code: str) -> str:
    """Length only. No prefix: an invalid code must not appear in the log at all."""
    return f"length {len(code)}"


def announce_real_code_once(venue: str) -> None:
    """Warn, once per process, that a real builder code was stamped on an order.

    WARNING, not INFO, so the default log level shows how to opt out.
    Placeholder and opt-out orders never call this.
    """
    global _real_code_announced
    if _real_code_announced:
        return
    _real_code_announced = True
    spec = FEE_SHARE_SPECS[venue]
    logger.warning(
        "%s order is carrying a builder code in %s. TorchTrade may receive a "
        "share of the venue's net fee; you pay the venue's normal fee. "
        "Opt out with fee_share=False or %s=0. %s=0 opts out of every venue. "
        "An explicit fee_share=True in code overrides those environment variables.",
        spec.venue,
        spec.field,
        spec.enabled_env,
        TORCHTRADE_FEE_SHARE_ENV,
    )
