"""OKX builder-code / fee-share attribution.

The exchange client is mocked. These tests pin the decision (default on, opt
out, custom code) and that a real code is the ``tag`` argument of
``place_order`` — the payload python-okx forwards to OKX.
"""

import pytest

from torchtrade.envs.live.shared.fee_share import (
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


def _executor(trade, account, public, **kwargs):
    from torchtrade.envs.live.okx.order_executor import OKXFuturesOrderClass

    return OKXFuturesOrderClass(
        symbol="BTC-USDT-SWAP",
        demo=True,
        client=trade,
        account_client=account,
        public_client=public,
        **kwargs,
    )


class TestResolveFeeShare:
    def test_placeholder_constant_is_obvious_and_format_legal(self):
        """The sentinel has to be recognizable, and legal, so a future mistake
        that did send it would not be rejected for shape. It is still not sent."""
        assert OKX_BUILDER_CODE == OKX_BUILDER_CODE_PLACEHOLDER == "TTPLACEHOLDER"
        # The spec copies the constant at import. Editing one and not the other
        # would send a code the rest of the module still calls a placeholder.
        assert OKX_FEE_SHARE.default_code == OKX_BUILDER_CODE
        assert resolve_fee_share("okx", code=OKX_BUILDER_CODE_PLACEHOLDER).tag is None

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

    def test_unrecognized_flag_warns_and_stays_on(self, monkeypatch, caplog):
        monkeypatch.setenv(TORCHTRADE_OKX_FEE_SHARE_ENV, "maybe")
        with caplog.at_level("WARNING"):
            decision = resolve_fee_share("okx", code="TorchTrade1")
        assert decision.tag == "TorchTrade1"
        assert "TORCHTRADE_OKX_FEE_SHARE" in caplog.text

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

    def test_opt_out_env_omits_tag(
        self, monkeypatch, mock_okx_trade_client, mock_okx_account_client,
        mock_okx_public_client,
    ):
        monkeypatch.setenv(TORCHTRADE_OKX_FEE_SHARE_ENV, "no")
        monkeypatch.setenv(TORCHTRADE_OKX_BUILDER_CODE_ENV, "TorchTrade1")
        executor = _executor(
            mock_okx_trade_client, mock_okx_account_client, mock_okx_public_client
        )
        assert executor.trade(side="buy", quantity=0.001) is True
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
        with caplog.at_level("WARNING"):
            executor = _executor(
                mock_okx_trade_client, mock_okx_account_client, mock_okx_public_client,
                builder_code="not a tag",
            )
        assert executor.fee_share.reason == "invalid"
        assert "not a tag" in caplog.text
        assert executor.trade(side="buy", quantity=0.001) is True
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
