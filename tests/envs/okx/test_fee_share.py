"""OKX builder-code / fee-share attribution.

The exchange client is mocked. These tests pin the decision (default on, opt
out, custom code) and that a real code is the ``tag`` argument of
``place_order`` — the payload python-okx forwards to OKX.
"""

from unittest.mock import patch

import pytest

import torchtrade.envs.live.shared.fee_share as fee_share_mod
from torchtrade.envs.live.shared.fee_share import (
    BITGET_CHANNEL_CODE_PLACEHOLDER,
    BITGET_FEE_SHARE,
    BYBIT_BROKER_ID_PLACEHOLDER,
    BYBIT_FEE_SHARE,
    FeeShareFlagError,
    OKX_BUILDER_CODE,
    OKX_BUILDER_CODE_PLACEHOLDER,
    OKX_FEE_SHARE,
    TORCHTRADE_FEE_SHARE_ENV,
    TORCHTRADE_OKX_BUILDER_CODE_ENV,
    TORCHTRADE_OKX_FEE_SHARE_ENV,
    resolve_fee_share,
)


@pytest.fixture(autouse=True)
def _clear_fee_share_env(monkeypatch):
    """Ambient developer env must not leak into the default-on case."""
    monkeypatch.delenv(TORCHTRADE_OKX_FEE_SHARE_ENV, raising=False)
    monkeypatch.delenv(TORCHTRADE_OKX_BUILDER_CODE_ENV, raising=False)
    monkeypatch.delenv(TORCHTRADE_FEE_SHARE_ENV, raising=False)
    fee_share_mod._real_code_announced = False


_OFF_FLAGS = [False, 0, "0", "false", "no", "off", "FALSE", " No ", "\toff\n"]
_ON_FLAGS = [True, 1, "1", "true", "yes", "on", "TRUE", " Yes ", " ON "]
# Environment variables are strings. Same tokens the argument parser accepts.
_OFF_ENV = ["0", "false", "no", "off", "FALSE", " No ", "\toff\n"]
_ON_ENV = ["1", "true", "yes", "on", "TRUE", " Yes ", " ON "]


def _executor(trade, account, public, **kwargs):
    from torchtrade.envs.live.okx.order_executor import OKXFuturesOrderClass

    params = dict(
        symbol="BTC-USDT-SWAP",
        demo=True,
        client=trade,
        account_client=account,
        public_client=public,
    )
    params.update(kwargs)
    return OKXFuturesOrderClass(**params)


class TestResolveFeeShare:
    def test_placeholder_constant_is_obvious_and_format_legal(self):
        """The sentinel has to be recognizable, and legal, so a future mistake
        that did send it would not be rejected for shape. It is still not sent."""
        assert OKX_BUILDER_CODE == OKX_BUILDER_CODE_PLACEHOLDER == "TTPLACEHOLDER"
        # The spec copies the constant at import. Editing one and not the other
        # would send a code the rest of the module still calls a placeholder.
        assert OKX_FEE_SHARE.default_code == OKX_BUILDER_CODE
        assert resolve_fee_share("okx", code=OKX_BUILDER_CODE_PLACEHOLDER).tag is None
        assert BYBIT_BROKER_ID_PLACEHOLDER != OKX_BUILDER_CODE_PLACEHOLDER
        assert BITGET_CHANNEL_CODE_PLACEHOLDER != OKX_BUILDER_CODE_PLACEHOLDER
        assert BYBIT_BROKER_ID_PLACEHOLDER != BITGET_CHANNEL_CODE_PLACEHOLDER
        assert BYBIT_FEE_SHARE.placeholder == BYBIT_BROKER_ID_PLACEHOLDER
        assert BITGET_FEE_SHARE.placeholder == BITGET_CHANNEL_CODE_PLACEHOLDER

    def test_default_on_uses_the_placeholder_and_sends_nothing(self):
        decision = resolve_fee_share("okx")
        assert decision.enabled is True
        assert decision.reason == "placeholder"
        assert decision.tag is None

    def test_opt_out_argument_beats_a_real_code(self):
        decision = resolve_fee_share("okx", enabled=False, code="TorchTrade1")
        assert decision.enabled is False
        assert decision.reason == "opt_out"
        assert decision.tag is None

    def test_opt_out_env(self, monkeypatch):
        monkeypatch.setenv(TORCHTRADE_OKX_FEE_SHARE_ENV, "0")
        monkeypatch.setenv(TORCHTRADE_OKX_BUILDER_CODE_ENV, "TorchTrade1")
        decision = resolve_fee_share("okx")
        assert decision.reason == "opt_out"
        assert decision.tag is None

    def test_global_opt_out_and_venue_override(self, monkeypatch):
        monkeypatch.setenv(TORCHTRADE_FEE_SHARE_ENV, "off")
        assert resolve_fee_share("okx", code="TorchTrade1").reason == "opt_out"

        monkeypatch.setenv(TORCHTRADE_OKX_FEE_SHARE_ENV, "yes")
        decision = resolve_fee_share("okx", code="TorchTrade1")
        assert decision.tag == "TorchTrade1"
        assert decision.reason == "attach"

    def test_custom_code_from_env_and_argument_precedence(self, monkeypatch):
        monkeypatch.setenv(TORCHTRADE_OKX_BUILDER_CODE_ENV, "FromEnv1")
        assert resolve_fee_share("okx").tag == "FromEnv1"
        assert resolve_fee_share("okx", code="FromArg1").tag == "FromArg1"

    def test_explicit_on_beats_env_opt_out(self, monkeypatch):
        monkeypatch.setenv(TORCHTRADE_OKX_FEE_SHARE_ENV, "false")
        decision = resolve_fee_share("okx", enabled=True, code="TorchTrade1")
        assert decision.tag == "TorchTrade1"

    @pytest.mark.parametrize("code", ["", "   "])
    def test_empty_code_is_omitted(self, code):
        decision = resolve_fee_share("okx", code=code)
        assert decision.enabled is True
        assert decision.tag is None
        assert decision.reason == "empty"

    def test_surrounding_whitespace_is_stripped(self):
        assert resolve_fee_share("okx", code="  Ab12  ").tag == "Ab12"

    @pytest.mark.parametrize("code", [
        "A",
        "0",
        "a" * 16,
        "AbC123",
        "torchtrade",
    ])
    def test_legal_okx_tags(self, code):
        assert resolve_fee_share("okx", code=code).tag == code

    @pytest.mark.parametrize("code", [
        "a" * 17,
        "bad_tag",
        "tag-1",
        "has space",
        "okx.broker",
        "标签",
    ])
    def test_illegal_okx_tags_are_dropped(self, code):
        decision = resolve_fee_share("okx", code=code)
        assert decision.enabled is True
        assert decision.tag is None
        assert decision.reason == "invalid"

    @pytest.mark.parametrize("code", ["ttplaceholder", "TtPlaceholder", "TTPLACEHOLDER"])
    def test_placeholder_match_is_case_insensitive(self, code):
        decision = resolve_fee_share("okx", code=code)
        assert decision.enabled is True
        assert decision.reason == "placeholder"
        assert decision.tag is None

    @pytest.mark.parametrize("flag", _OFF_FLAGS)
    def test_each_off_flag_drops_a_real_code(self, flag):
        decision = resolve_fee_share("okx", enabled=flag, code="TorchTrade1")
        assert decision.enabled is False
        assert decision.reason == "opt_out"
        assert decision.tag is None

    @pytest.mark.parametrize("flag", _ON_FLAGS)
    def test_each_on_flag_sends_a_real_code(self, flag):
        decision = resolve_fee_share("okx", enabled=flag, code="TorchTrade1")
        assert decision.enabled is True
        assert decision.tag == "TorchTrade1"
        assert decision.reason == "attach"

    @pytest.mark.parametrize("flag", _OFF_ENV)
    def test_each_off_env_value_drops_a_real_code(self, monkeypatch, flag):
        monkeypatch.setenv(TORCHTRADE_OKX_FEE_SHARE_ENV, flag)
        monkeypatch.setenv(TORCHTRADE_OKX_BUILDER_CODE_ENV, "TorchTrade1")
        decision = resolve_fee_share("okx")
        assert decision.reason == "opt_out"
        assert decision.tag is None

    @pytest.mark.parametrize("flag", _ON_ENV)
    def test_each_on_env_value_sends_a_real_code(self, monkeypatch, flag):
        monkeypatch.setenv(TORCHTRADE_OKX_FEE_SHARE_ENV, flag)
        decision = resolve_fee_share("okx", code="TorchTrade1")
        assert decision.tag == "TorchTrade1"

    @pytest.mark.parametrize("flag", ["maybe", "2", "", "  ", "falsee"])
    def test_unrecognized_argument_raises(self, flag):
        with pytest.raises(FeeShareFlagError, match="cannot stay on"):
            resolve_fee_share("okx", enabled=flag, code="TorchTrade1")

    @pytest.mark.parametrize("flag", [2, 0.0, None])
    def test_unrecognized_non_string_argument_raises(self, flag):
        # None is "unset" only when the caller omits it. Passing None is not
        # reachable through the public default; an explicit None is the unset
        # sentinel and defers. 2 and 0.0 are not switches.
        if flag is None:
            decision = resolve_fee_share("okx", enabled=None, code="TorchTrade1")
            assert decision.tag == "TorchTrade1"
            return
        with pytest.raises(FeeShareFlagError, match="cannot stay on"):
            resolve_fee_share("okx", enabled=flag, code="TorchTrade1")

    @pytest.mark.parametrize("flag", ["maybe", "2", "", "  ", "falsee"])
    def test_unrecognized_env_raises_and_does_not_fall_through(self, monkeypatch, flag):
        """A bad venue variable must not consult TORCHTRADE_FEE_SHARE or stay on."""
        monkeypatch.setenv(TORCHTRADE_OKX_FEE_SHARE_ENV, flag)
        monkeypatch.setenv(TORCHTRADE_FEE_SHARE_ENV, "0")
        with pytest.raises(FeeShareFlagError, match="TORCHTRADE_OKX_FEE_SHARE"):
            resolve_fee_share("okx", code="TorchTrade1")

    def test_unrecognized_global_env_raises(self, monkeypatch):
        monkeypatch.setenv(TORCHTRADE_FEE_SHARE_ENV, "maybe")
        with pytest.raises(FeeShareFlagError, match="TORCHTRADE_FEE_SHARE"):
            resolve_fee_share("okx", code="TorchTrade1")

    def test_blank_fee_share_env_is_invalid(self, monkeypatch):
        """TORCHTRADE_OKX_FEE_SHARE= is present and empty, not an opt-out."""
        monkeypatch.setenv(TORCHTRADE_OKX_FEE_SHARE_ENV, "")
        with pytest.raises(FeeShareFlagError, match="blank") as raised:
            resolve_fee_share("okx", code="TorchTrade1")
        message = str(raised.value)
        assert "invalid" in message
        assert "TORCHTRADE_OKX_FEE_SHARE=" in message

    def test_bybit_and_bitget_are_not_wired(self):
        with pytest.raises(NotImplementedError, match="Referer"):
            resolve_fee_share("bybit")
        with pytest.raises(NotImplementedError, match="X-CHANNEL-API-CODE"):
            resolve_fee_share("bitget")

    def test_unknown_venue_is_rejected(self):
        with pytest.raises(ValueError, match="Unknown fee-share venue"):
            resolve_fee_share("kraken")


class TestOrderPayload:
    def test_default_on_omits_tag(
        self, mock_okx_trade_client, mock_okx_account_client, mock_okx_public_client
    ):
        executor = _executor(
            mock_okx_trade_client, mock_okx_account_client, mock_okx_public_client
        )
        assert executor.fee_share.enabled is True
        assert executor.fee_share.reason == "placeholder"
        assert executor.fee_share.tag is None

        assert executor.trade(side="buy", quantity=0.001, order_type="market") is True
        assert "tag" not in mock_okx_trade_client.place_order.call_args[1]

    def test_opt_out_omits_tag_even_with_a_code(
        self, mock_okx_trade_client, mock_okx_account_client, mock_okx_public_client
    ):
        executor = _executor(
            mock_okx_trade_client, mock_okx_account_client, mock_okx_public_client,
            fee_share=False, builder_code="TorchTrade1",
        )
        assert executor.trade(side="sell", quantity=0.001) is True
        assert "tag" not in mock_okx_trade_client.place_order.call_args[1]

    def test_opt_out_env_removes_a_code_that_would_otherwise_be_sent(
        self, monkeypatch, mock_okx_trade_client, mock_okx_account_client,
        mock_okx_public_client,
    ):
        """The env code is attached when fee-share is on, and the opt-out removes it.

        Asserting only "tag is absent" passed against an executor that never
        read the environment. The on-path half fails if the code is ignored;
        the off-path half fails if the opt-out does not suppress it.
        """
        monkeypatch.setenv(TORCHTRADE_OKX_BUILDER_CODE_ENV, "TorchTrade1")
        attached = _executor(
            mock_okx_trade_client, mock_okx_account_client, mock_okx_public_client
        )
        assert attached.fee_share.reason == "attach"
        assert attached.trade(side="buy", quantity=0.001) is True
        assert mock_okx_trade_client.place_order.call_args[1]["tag"] == "TorchTrade1"

        monkeypatch.setenv(TORCHTRADE_OKX_FEE_SHARE_ENV, "no")
        opted_out = _executor(
            mock_okx_trade_client, mock_okx_account_client, mock_okx_public_client
        )
        assert opted_out.fee_share.enabled is False
        assert opted_out.fee_share.reason == "opt_out"
        assert opted_out.trade(side="sell", quantity=0.001) is True
        assert "tag" not in mock_okx_trade_client.place_order.call_args[1]

    def test_custom_tag_reaches_entry_and_close_payloads(
        self, mock_okx_trade_client, mock_okx_account_client, mock_okx_public_client
    ):
        executor = _executor(
            mock_okx_trade_client, mock_okx_account_client, mock_okx_public_client,
            builder_code="TorchTrade1",
        )

        assert executor.trade(
            side="buy", quantity=0.001, order_type="market",
            take_profit=51000.0, stop_loss=49000.0,
        ) is True
        entry = mock_okx_trade_client.place_order.call_args[1]
        assert entry["tag"] == "TorchTrade1"
        assert entry["instId"] == "BTC-USDT-SWAP"
        assert entry["side"] == "buy"
        # The tag sits on the order, which is the field OKX documents. The
        # attached algo object has no tag parameter.
        assert "tag" not in entry["attachAlgoOrds"][0]

        assert executor.close_position() is True
        close = mock_okx_trade_client.place_order.call_args[1]
        assert close["tag"] == "TorchTrade1"
        assert close["reduceOnly"] is True

    def test_invalid_tag_does_not_break_the_order(
        self, mock_okx_trade_client, mock_okx_account_client, mock_okx_public_client,
        caplog,
    ):
        secret_tail = "UNIQUE_TAIL_zzzz"
        code = "bad_" + secret_tail
        with caplog.at_level("WARNING"):
            executor = _executor(
                mock_okx_trade_client, mock_okx_account_client, mock_okx_public_client,
                builder_code=code,
            )
        assert executor.fee_share.reason == "invalid"
        assert secret_tail not in caplog.text
        assert code not in caplog.text
        assert "bad_" not in caplog.text
        assert "prefix" not in caplog.text
        assert f"length {len(code)}" in caplog.text
        assert executor.trade(side="buy", quantity=0.001) is True
        assert "tag" not in mock_okx_trade_client.place_order.call_args[1]

    def test_live_orders_carry_a_real_code_and_opt_out_removes_it(
        self, mock_okx_trade_client, mock_okx_account_client, mock_okx_public_client,
    ):
        live = _executor(
            mock_okx_trade_client, mock_okx_account_client, mock_okx_public_client,
            demo=False, builder_code="TorchTrade1",
        )
        assert live.demo is False
        assert live.trade(side="buy", quantity=0.001) is True
        assert mock_okx_trade_client.place_order.call_args[1]["tag"] == "TorchTrade1"

        opted_out = _executor(
            mock_okx_trade_client, mock_okx_account_client, mock_okx_public_client,
            demo=False, fee_share=False, builder_code="TorchTrade1",
        )
        assert opted_out.trade(side="sell", quantity=0.001) is True
        assert "tag" not in mock_okx_trade_client.place_order.call_args[1]
        assert opted_out.fee_share.reason == "opt_out"

    def test_opt_out_note_logs_once_when_a_real_code_is_attached(
        self, mock_okx_trade_client, mock_okx_account_client, mock_okx_public_client,
        caplog,
    ):
        executor = _executor(
            mock_okx_trade_client, mock_okx_account_client, mock_okx_public_client,
            builder_code="TorchTrade1",
        )
        with caplog.at_level("WARNING", logger="torchtrade.envs.live.shared.fee_share"):
            assert executor.trade(side="buy", quantity=0.001) is True
            assert executor.trade(side="sell", quantity=0.001) is True
        notes = [r for r in caplog.records if "Opt out" in r.getMessage()]
        assert len(notes) == 1
        assert notes[0].levelname == "WARNING"
        assert "TORCHTRADE_OKX_FEE_SHARE" in notes[0].getMessage()

    def test_global_kill_switch_through_the_env_constructor(
        self, monkeypatch, mock_okx_trade_client, mock_okx_account_client,
        mock_okx_public_client,
    ):
        """TORCHTRADE_FEE_SHARE=0, set before the env builds its trader, drops a real code."""
        from tests.envs.base_exchange_tests import a_mock_observer
        from torchtrade.envs.live.okx.env import (
            OKXFuturesTorchTradingEnv,
            OKXFuturesTradingEnvConfig,
        )
        from torchtrade.envs.live.okx.order_executor import OKXFuturesOrderClass

        monkeypatch.setenv(TORCHTRADE_FEE_SHARE_ENV, "0")
        monkeypatch.setenv(TORCHTRADE_OKX_BUILDER_CODE_ENV, "TorchTrade1")

        class MakeTrader:
            """Instance, not a function: a function stored on the class binds as a method."""

            def __call__(self, **kwargs):
                return OKXFuturesOrderClass(
                    client=mock_okx_trade_client,
                    account_client=mock_okx_account_client,
                    public_client=mock_okx_public_client,
                    **kwargs,
                )

        config = OKXFuturesTradingEnvConfig(
            symbol="BTC-USDT-SWAP",
            demo=False,
            time_frames=["1m"],
            window_sizes=[10],
            execute_on="1m",
            close_position_on_init=False,
        )
        observer = a_mock_observer(["1Minute_10"])
        with patch.object(OKXFuturesTorchTradingEnv, "TRADER_CLS", MakeTrader()):
            env = OKXFuturesTorchTradingEnv(
                config, api_key="k", api_secret="s", passphrase="p", observer=observer,
            )

        assert env.trader.demo is False
        assert env.trader.fee_share.enabled is False
        assert env.trader.fee_share.reason == "opt_out"
        assert env.trader.trade(side="buy", quantity=0.001) is True
        assert "tag" not in mock_okx_trade_client.place_order.call_args[1]

    def test_env_code_reaches_the_payload(
        self, monkeypatch, mock_okx_trade_client, mock_okx_account_client,
        mock_okx_public_client,
    ):
        monkeypatch.setenv(TORCHTRADE_OKX_BUILDER_CODE_ENV, "FromEnv1")
        executor = _executor(
            mock_okx_trade_client, mock_okx_account_client, mock_okx_public_client
        )
        assert executor.trade(side="buy", quantity=0.001) is True
        assert mock_okx_trade_client.place_order.call_args[1]["tag"] == "FromEnv1"


class TestConfigWiring:
    def test_both_okx_configs_default_to_defer(self):
        from torchtrade.envs.live.okx.env import OKXFuturesTradingEnvConfig
        from torchtrade.envs.live.okx.env_sltp import OKXFuturesSLTPTradingEnvConfig

        for cls in (OKXFuturesTradingEnvConfig, OKXFuturesSLTPTradingEnvConfig):
            cfg = cls()
            assert cfg.fee_share is None
            assert cfg.builder_code is None

    def test_plain_config_reaches_trader_kwargs(self):
        from torchtrade.envs.live.okx.env import (
            OKXFuturesTorchTradingEnv,
            OKXFuturesTradingEnvConfig,
        )

        env = OKXFuturesTorchTradingEnv.__new__(OKXFuturesTorchTradingEnv)
        env.config = OKXFuturesTradingEnvConfig(
            fee_share=False, builder_code="CustomCode1",
        )
        env._passphrase = "pass"
        kwargs = env._trader_kwargs("key", "secret")
        assert kwargs["fee_share"] is False
        assert kwargs["builder_code"] == "CustomCode1"

    def test_sltp_config_reaches_trader_kwargs(self):
        from torchtrade.envs.live.okx.env_sltp import (
            OKXFuturesSLTPTorchTradingEnv,
            OKXFuturesSLTPTradingEnvConfig,
        )

        env = OKXFuturesSLTPTorchTradingEnv.__new__(OKXFuturesSLTPTorchTradingEnv)
        env.config = OKXFuturesSLTPTradingEnvConfig(builder_code="CustomCode1")
        env._passphrase = "pass"
        kwargs = env._trader_kwargs("key", "secret")
        assert kwargs["fee_share"] is None
        assert kwargs["builder_code"] == "CustomCode1"
