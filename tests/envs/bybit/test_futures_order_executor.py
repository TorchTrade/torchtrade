"""Tests for BybitFuturesOrderClass with pybit."""

import pytest
from unittest.mock import MagicMock
from torchtrade.envs.core.state import POSITION_UNKNOWN


class TestBybitFuturesOrderClass:
    """Tests for BybitFuturesOrderClass using pybit."""

    @pytest.fixture
    def order_executor(self, mock_pybit_client):
        """Create order executor with mock pybit client."""
        from torchtrade.envs.live.bybit.order_executor import (
            BybitFuturesOrderClass,
            MarginMode,
            PositionMode,
        )

        executor = BybitFuturesOrderClass(
            symbol="BTCUSDT",
            trade_mode="quantity",
            demo=True,
            leverage=10,
            margin_mode=MarginMode.ISOLATED,
            position_mode=PositionMode.ONE_WAY,
            api_key="test_key",
            api_secret="test_secret",
            client=mock_pybit_client,
        )
        return executor

    @pytest.mark.parametrize("symbol,expected", [
        ("BTCUSDT", "BTCUSDT"),
        ("BTC/USDT", "BTCUSDT"),
        ("BTC/USDT:USDT", "BTCUSDT"),
        (" btcusdt ", "BTCUSDT"),
        (" BTC/USDT ", "BTCUSDT"),
    ])
    def test_symbol_normalization(self, mock_pybit_client, symbol, expected):
        """Test that symbol formats are normalized."""
        from torchtrade.envs.live.bybit.order_executor import BybitFuturesOrderClass

        executor = BybitFuturesOrderClass(
            symbol=symbol,
            client=mock_pybit_client,
        )
        assert executor.symbol == expected

    @pytest.mark.parametrize("side,expected_side", [
        ("buy", "Buy"),
        ("sell", "Sell"),
    ])
    def test_market_order(self, order_executor, mock_pybit_client, side, expected_side):
        """Test placing a market order (buy or sell)."""
        success = order_executor.trade(side=side, quantity=0.001, order_type="market")

        assert success is True
        mock_pybit_client.place_order.assert_called()
        call_kwargs = mock_pybit_client.place_order.call_args[1]
        assert call_kwargs["symbol"] == "BTCUSDT"
        assert call_kwargs["side"] == expected_side
        assert call_kwargs["orderType"] == "Market"
        assert call_kwargs["qty"] == "0.001"

    def test_order_call_has_no_broker_field(self, order_executor, mock_pybit_client):
        """Bybit fee-share is not wired, so place_order gains no broker field."""
        assert order_executor.trade(side="buy", quantity=0.001, order_type="market") is True
        kwargs = mock_pybit_client.place_order.call_args.kwargs
        forbidden = {
            "tag", "referer", "Referer", "referral_id", "referralId",
            "X-Referer", "brokerId", "broker_id",
        }
        assert forbidden.isdisjoint(kwargs), sorted(forbidden & set(kwargs))

    def test_bracket_order_with_tp_sl(self, order_executor, mock_pybit_client):
        """Test placing bracket order with take profit and stop loss."""
        success = order_executor.trade(
            side="buy",
            quantity=0.001,
            order_type="market",
            take_profit=51000.0,
            stop_loss=49000.0,
        )

        assert success is True
        call_kwargs = mock_pybit_client.place_order.call_args[1]
        assert call_kwargs["takeProfit"] == "51000.00"
        assert call_kwargs["stopLoss"] == "49000.00"

    @pytest.mark.parametrize("raw_tp,raw_sl,expected_tp,expected_sl", [
        (82622.2122, 84291.4358, "82622.21", "84291.44"),  # Rounded to 2 dp (tick=0.01)
        (51234.5678, 48765.4321, "51234.57", "48765.43"),  # Many decimal places
    ])
    def test_bracket_order_prices_rounded_to_tick(self, order_executor, mock_pybit_client, raw_tp, raw_sl, expected_tp, expected_sl):
        """SL/TP prices must be rounded to tick size before submission."""
        success = order_executor.trade(
            side="buy",
            quantity=0.001,
            order_type="market",
            take_profit=raw_tp,
            stop_loss=raw_sl,
        )

        assert success is True
        call_kwargs = mock_pybit_client.place_order.call_args[1]
        assert call_kwargs["takeProfit"] == expected_tp
        assert call_kwargs["stopLoss"] == expected_sl

    def test_tick_size_fetched_at_init(self, order_executor):
        """Tick size should be cached from instrument info at init."""
        assert order_executor._tick_size == 0.01
        assert order_executor._tick_decimals == 2

    def test_round_price_without_precision(self, mock_pybit_client):
        """When tick size fetch fails, prices pass through unmodified."""
        from torchtrade.envs.live.bybit.order_executor import BybitFuturesOrderClass

        mock_pybit_client.get_instruments_info = MagicMock(side_effect=Exception("API down"))

        executor = BybitFuturesOrderClass(
            symbol="BTCUSDT", client=mock_pybit_client,
        )
        assert executor._tick_size is None
        assert executor._round_price(82622.2122) == 82622.2122

    def test_get_status_with_position(self, order_executor):
        """Test getting position status."""
        status = order_executor.get_status()

        assert "position_status" in status
        pos = status["position_status"]
        assert pos is not None
        assert pos.qty > 0  # Long position
        assert pos.entry_price == 50000.0
        assert pos.mark_price == 50100.0
        assert pos.leverage == 10

    def test_get_status_no_position(self, order_executor, mock_pybit_client):
        """Test get_status when no position exists."""
        mock_pybit_client.get_positions = MagicMock(return_value={
            "retCode": 0,
            "result": {"list": [{"symbol": "BTCUSDT", "size": "0", "side": "Buy"}]},
        })

        status = order_executor.get_status()
        assert status["position_status"] is None

    def test_get_status_short_position(self, order_executor, mock_short_position):
        """Test get_status with short position (negative qty)."""
        order_executor.client = mock_short_position
        status = order_executor.get_status()
        assert status["position_status"].qty < 0

    @pytest.mark.parametrize("account_mode,expected", [
        ("ISOLATED_MARGIN", "isolated"),
        ("REGULAR_MARGIN", "cross"),
        ("PORTFOLIO_MARGIN", "portfolio"),
    ])
    def test_v5_uta_uses_account_info_not_deprecated_trade_mode(
        self, order_executor, mock_pybit_client, account_mode, expected
    ):
        """V5 position tradeMode is always 0; UTA marginMode is authoritative."""
        position = mock_pybit_client.get_positions.return_value["result"]["list"][0]
        position["tradeMode"] = "0"
        position["liqPrice"] = ""
        mock_pybit_client.get_account_info.return_value = {
            "retCode": 0,
            "result": {"marginMode": account_mode, "unifiedMarginStatus": 5},
        }

        status = order_executor.get_status()["position_status"]

        assert status.margin_mode == expected
        assert status.liquidation_price == 0.0
        mock_pybit_client.get_account_info.assert_called_once_with()

    @pytest.mark.parametrize("account_response", [
        {"retCode": 10001, "retMsg": "unsupported", "result": {}},
        {"retCode": 0, "result": {"marginMode": ""}},
        {"retCode": 0, "result": {"marginMode": "NEW_MODE"}},
    ])
    def test_supported_account_info_never_falls_back_to_v5_trade_mode_zero(
        self, order_executor, mock_pybit_client, account_response
    ):
        position = mock_pybit_client.get_positions.return_value["result"]["list"][0]
        position["tradeMode"] = "0"
        position["liqPrice"] = ""
        mock_pybit_client.get_account_info.return_value = account_response

        assert order_executor.get_status()["position_status"].margin_mode is None

    def test_legacy_client_without_account_info_uses_position_trade_mode(self, order_executor):
        """Compatibility is limited to clients that genuinely lack the V5 endpoint."""
        position = {"tradeMode": "1"}
        del order_executor.client.get_account_info

        assert order_executor._get_actual_margin_mode(position) == "isolated"

    def test_get_account_balance(self, order_executor):
        """Test getting account balance."""
        balance = order_executor.get_account_balance()

        assert balance["total_wallet_balance"] == 1000.0
        assert balance["available_balance"] == 900.0
        assert "total_unrealized_profit" in balance
        assert "total_margin_balance" in balance
        assert balance["total_maintenance_margin"] is None

    @pytest.mark.parametrize("raw,expected", [
        ("4.4", 4.4),
        ("0", 0.0),
        ("", None),
        (None, None),
    ])
    def test_get_account_balance_parses_unified_maintenance(
        self, order_executor, mock_pybit_client, raw, expected
    ):
        account = mock_pybit_client.get_wallet_balance.return_value["result"]["list"][0].copy()
        account["totalMaintenanceMargin"] = raw
        mock_pybit_client.get_wallet_balance.return_value = {
            "retCode": 0,
            "result": {"list": [account]},
        }

        assert order_executor.get_account_balance()["total_maintenance_margin"] == expected

    @pytest.mark.parametrize("position_fixture,expected_side", [
        ("mock_pybit_client", "Sell"),      # Long position -> close with Sell
        ("mock_short_position", "Buy"),     # Short position -> close with Buy
    ])
    def test_close_position(self, order_executor, position_fixture, expected_side, request):
        """Test closing long and short positions sends correct opposite side."""
        client = request.getfixturevalue(position_fixture)
        order_executor.client = client
        success = order_executor.close_position()

        assert success is True
        call_kwargs = client.place_order.call_args[1]
        assert call_kwargs["reduceOnly"] is True
        assert call_kwargs["side"] == expected_side

    @pytest.mark.parametrize("close_side,expected_idx", [
        ("Sell", 1),  # Closing long -> positionIdx=1
        ("Buy", 2),   # Closing short -> positionIdx=2
    ])
    def test_close_position_hedge_mode(self, mock_pybit_client, close_side, expected_idx):
        """Hedge mode close_position must use correct positionIdx."""
        from torchtrade.envs.live.bybit.order_executor import (
            BybitFuturesOrderClass, PositionMode,
        )
        # Setup position fixture based on which side we're closing
        if close_side == "Sell":
            # Long position (default mock is long)
            pass
        else:
            # Short position
            mock_pybit_client.get_positions = MagicMock(return_value={
                "retCode": 0,
                "result": {"list": [{
                    "symbol": "BTCUSDT", "size": "0.001", "side": "Sell",
                    "avgPrice": "50000.0", "markPrice": "49900.0",
                    "unrealisedPnl": "0.1", "leverage": "10",
                    "tradeMode": "1", "liqPrice": "55000.0", "positionValue": "49.9",
                }]},
            })

        executor = BybitFuturesOrderClass(
            symbol="BTCUSDT",
            position_mode=PositionMode.HEDGE,
            client=mock_pybit_client,
        )
        executor.close_position()
        call_kwargs = mock_pybit_client.place_order.call_args[1]
        assert call_kwargs["positionIdx"] == expected_idx

    def test_close_position_no_position(self, order_executor, mock_pybit_client):
        """Test closing when no position exists."""
        mock_pybit_client.get_positions = MagicMock(return_value={
            "retCode": 0,
            "result": {"list": [{"symbol": "BTCUSDT", "size": "0", "side": "Buy"}]},
        })

        success = order_executor.close_position()
        assert success is True

    def test_cancel_open_orders(self, order_executor, mock_pybit_client):
        """Test cancelling all open orders."""
        success = order_executor.cancel_open_orders()

        assert success is True
        mock_pybit_client.cancel_all_orders.assert_called_once()
        call_kwargs = mock_pybit_client.cancel_all_orders.call_args[1]
        assert call_kwargs["category"] == "linear"
        assert call_kwargs["symbol"] == "BTCUSDT"

    @pytest.mark.parametrize("ret_code,expected_success,expect_mode_changed", [
        (0, True, True),        # Success: mode updated
        (110026, False, False), # Rejected: mode stays at original
    ], ids=["success", "rejected"])
    def test_set_margin_mode_validates_retcode(self, order_executor, mock_pybit_client, ret_code, expected_success, expect_mode_changed):
        """set_margin_mode must validate retCode and only update local state on success."""
        from torchtrade.envs.live.bybit.order_executor import MarginMode

        original_mode = order_executor.margin_mode
        mock_pybit_client.switch_margin_mode = MagicMock(return_value={
            "retCode": ret_code,
            "retMsg": "OK" if ret_code == 0 else "Margin mode not modified",
        })
        result = order_executor.set_margin_mode(MarginMode.CROSSED)
        assert result is expected_success
        if expect_mode_changed:
            assert order_executor.margin_mode == MarginMode.CROSSED
        else:
            assert order_executor.margin_mode == original_mode

    def test_trade_failure_handling(self, order_executor, mock_pybit_client):
        """Test that trade failures are handled gracefully."""
        mock_pybit_client.place_order = MagicMock(side_effect=Exception("API Error"))

        success = order_executor.trade(side="buy", quantity=0.001)
        assert success is False

    def test_margin_mode_enum_and_pybit_conversion(self):
        """Test MarginMode enum values and pybit conversion."""
        from torchtrade.envs.live.bybit.order_executor import MarginMode

        assert MarginMode.ISOLATED.value == "isolated"
        assert MarginMode.CROSSED.value == "crossed"
        assert MarginMode.ISOLATED.to_pybit() == 1
        assert MarginMode.CROSSED.to_pybit() == 0

    def test_one_way_mode_position_idx(self, order_executor, mock_pybit_client):
        """Test that one-way mode uses positionIdx=0."""
        order_executor.trade(side="buy", quantity=0.001)

        call_kwargs = mock_pybit_client.place_order.call_args[1]
        assert call_kwargs["positionIdx"] == 0

    def test_reduce_only_order(self, order_executor, mock_pybit_client):
        """Test placing a reduce-only order."""
        order_executor.trade(side="sell", quantity=0.001, reduce_only=True)

        call_kwargs = mock_pybit_client.place_order.call_args[1]
        assert call_kwargs["reduceOnly"] is True

    @pytest.mark.parametrize("side,reduce_only,expected_idx", [
        ("buy", False, 1),   # Opening long
        ("sell", False, 2),  # Opening short
        ("buy", True, 2),    # Closing short
        ("sell", True, 1),   # Closing long
    ])
    def test_hedge_mode_position_idx(self, mock_pybit_client, side, reduce_only, expected_idx):
        """Hedge mode must use correct positionIdx for open vs close trades."""
        from torchtrade.envs.live.bybit.order_executor import (
            BybitFuturesOrderClass, PositionMode,
        )
        executor = BybitFuturesOrderClass(
            symbol="BTCUSDT",
            position_mode=PositionMode.HEDGE,
            client=mock_pybit_client,
        )
        executor.trade(side=side, quantity=0.001, reduce_only=reduce_only)
        call_kwargs = mock_pybit_client.place_order.call_args[1]
        assert call_kwargs["positionIdx"] == expected_idx

    @pytest.mark.parametrize("qty,entry,mark,expected_pnl_pct", [
        (0.001, 50000, 51000, 0.02),     # Long, price up 2%
        (0.001, 50000, 49000, -0.02),    # Long, price down 2%
        (-0.001, 50000, 49000, 0.02),    # Short, price down 2% (profit)
        (-0.001, 50000, 51000, -0.02),   # Short, price up 2% (loss)
        (0.001, 0, 50000, 0.0),          # Zero entry price edge case
    ])
    def test_unrealized_pnl_pct(self, order_executor, qty, entry, mark, expected_pnl_pct):
        """Unrealized PnL % must be correct for long and short positions."""
        result = order_executor._calculate_unrealized_pnl_pct(qty, entry, mark)
        assert result == pytest.approx(expected_pnl_pct, abs=1e-6)

    @pytest.mark.parametrize("ticker_data,expected_price", [
        ({"markPrice": "50100.0"}, 50100.0),
        ({"lastPrice": "50050.0"}, 50050.0),  # Fallback to lastPrice
    ])
    def test_get_mark_price_fallback(self, order_executor, mock_pybit_client, ticker_data, expected_price):
        """Mark price should fall back to lastPrice when markPrice is missing."""
        mock_pybit_client.get_tickers = MagicMock(return_value={
            "retCode": 0, "result": {"list": [ticker_data]},
        })
        assert order_executor.get_mark_price() == expected_price

    @pytest.mark.parametrize("liq_price_value,expected", [
        ("45000.0", 45000.0),  # Normal value
        ("", 0.0),             # Empty string (Bybit returns this sometimes)
        (None, 0.0),           # None value
        ("0", 0.0),            # Zero string
    ])
    def test_get_status_liq_price_edge_cases(self, order_executor, mock_pybit_client, liq_price_value, expected):
        """liqPrice parsing must handle empty/None/normal values from Bybit."""
        position_data = {
            "symbol": "BTCUSDT", "size": "0.001", "side": "Buy",
            "avgPrice": "50000.0", "markPrice": "50100.0",
            "unrealisedPnl": "0.1", "leverage": "10",
            "tradeMode": "1", "positionValue": "50.1",
        }
        if liq_price_value is not None:
            position_data["liqPrice"] = liq_price_value
        # If None, don't include liqPrice key at all

        mock_pybit_client.get_positions = MagicMock(return_value={
            "retCode": 0, "result": {"list": [position_data]},
        })
        status = order_executor.get_status()
        assert status["position_status"].liquidation_price == expected

    def test_get_mark_price_no_data_raises(self, order_executor, mock_pybit_client):
        """Missing ticker data must raise RuntimeError."""
        mock_pybit_client.get_tickers = MagicMock(return_value={
            "retCode": 0, "result": {"list": [{}]},
        })
        with pytest.raises(RuntimeError):
            order_executor.get_mark_price()

    def test_limit_order_without_price_raises(self, order_executor):
        """Limit order without limit_price must raise ValueError."""
        with pytest.raises(ValueError, match="limit_price is required"):
            order_executor.trade(side="buy", quantity=0.001, order_type="limit")

    def test_limit_order_with_price_succeeds(self, order_executor, mock_pybit_client):
        """Limit order with limit_price must succeed."""
        success = order_executor.trade(
            side="buy", quantity=0.001, order_type="limit", limit_price=50000.0,
        )
        assert success is True
        call_kwargs = mock_pybit_client.place_order.call_args[1]
        assert call_kwargs["price"] == "50000.00"
        assert call_kwargs["orderType"] == "Limit"

    def test_get_status_hedge_mode_selects_nonzero(self, order_executor, mock_pybit_client):
        """get_status must select first non-zero position in hedge mode."""
        mock_pybit_client.get_positions = MagicMock(return_value={
            "retCode": 0,
            "result": {"list": [
                {"symbol": "BTCUSDT", "size": "0", "side": "Buy"},
                {
                    "symbol": "BTCUSDT", "size": "0.002", "side": "Sell",
                    "avgPrice": "50000.0", "markPrice": "49800.0",
                    "unrealisedPnl": "0.4", "leverage": "10",
                    "tradeMode": "1", "liqPrice": "55000.0", "positionValue": "99.6",
                },
            ]},
        })
        status = order_executor.get_status()
        assert status["position_status"] is not None
        assert status["position_status"].qty < 0  # Short

    def test_get_status_empty_positions(self, order_executor, mock_pybit_client):
        """get_status with all zero-size positions returns None."""
        mock_pybit_client.get_positions = MagicMock(return_value={
            "retCode": 0,
            "result": {"list": [
                {"symbol": "BTCUSDT", "size": "0", "side": "Buy"},
                {"symbol": "BTCUSDT", "size": "0", "side": "Sell"},
            ]},
        })
        status = order_executor.get_status()
        assert status["position_status"] is None

    def test_account_balance_fallback_to_contract(self, order_executor, mock_pybit_client):
        """get_account_balance falls back to CONTRACT when UNIFIED returns empty."""
        call_count = 0

        def mock_wallet_balance(accountType):
            nonlocal call_count
            call_count += 1
            if accountType == "UNIFIED":
                return {"retCode": 0, "result": {"list": []}}
            return {
                "retCode": 0,
                "result": {"list": [{
                    "totalEquity": "500.0",
                    "totalAvailableBalance": "400.0",
                    "totalPerpUPL": "0.0",
                    "totalMarginBalance": "500.0",
                }]},
            }

        mock_pybit_client.get_wallet_balance = MagicMock(side_effect=mock_wallet_balance)
        balance = order_executor.get_account_balance()
        assert balance["total_wallet_balance"] == 500.0
        assert balance["total_maintenance_margin"] is None
        assert call_count == 2  # Called UNIFIED then CONTRACT

    def test_account_balance_both_empty_raises(self, order_executor, mock_pybit_client):
        """get_account_balance raises when both UNIFIED and CONTRACT are empty."""
        mock_pybit_client.get_wallet_balance = MagicMock(return_value={
            "retCode": 0, "result": {"list": []},
        })
        with pytest.raises(RuntimeError, match="UNIFIED or CONTRACT"):
            order_executor.get_account_balance()

    @pytest.mark.parametrize("ret_code,ret_msg,expected", [
        (0, "OK", True),
        (110007, "Insufficient balance", False),
        (10001, "Invalid parameter", False),
    ], ids=["success", "insufficient-balance", "invalid-param"])
    def test_trade_validates_retcode(self, order_executor, mock_pybit_client, ret_code, ret_msg, expected):
        """trade() must return False when API returns non-zero retCode."""
        mock_pybit_client.place_order = MagicMock(return_value={
            "retCode": ret_code,
            "retMsg": ret_msg,
            "result": {"orderId": "123"} if ret_code == 0 else {},
        })
        result = order_executor.trade(side="buy", quantity=0.001)
        assert result is expected

    def test_close_position_requery_confirms_closed(self, order_executor, mock_pybit_client):
        """close_position must re-query to confirm when order fails."""
        # First get_positions call returns open position (for the close attempt)
        # place_order raises an exception
        # Second get_positions call returns no position (confirming it's closed)
        call_count = {"get_positions": 0}

        def mock_get_positions(**kwargs):
            call_count["get_positions"] += 1
            if call_count["get_positions"] == 1:
                return {
                    "retCode": 0,
                    "result": {"list": [{
                        "symbol": "BTCUSDT", "size": "0.001", "side": "Buy",
                        "avgPrice": "50000.0", "markPrice": "50100.0",
                        "unrealisedPnl": "0.1", "leverage": "10",
                        "tradeMode": "1", "liqPrice": "45000.0", "positionValue": "50.1",
                    }]},
                }
            # Re-query: position is now gone
            return {"retCode": 0, "result": {"list": []}}

        mock_pybit_client.get_positions = MagicMock(side_effect=mock_get_positions)
        mock_pybit_client.place_order = MagicMock(side_effect=Exception("Order failed"))

        success = order_executor.close_position()
        assert success is True
        assert call_count["get_positions"] == 2

    def test_close_position_requery_still_open(self, order_executor, mock_pybit_client):
        """close_position must return False when re-query shows position still open."""
        mock_pybit_client.place_order = MagicMock(side_effect=Exception("Order failed"))
        # get_positions always returns open position
        success = order_executor.close_position()
        assert success is False

    def test_get_lot_size_fetches_and_caches(self, order_executor, mock_pybit_client):
        """get_lot_size must return cached data from init-time instrument fetch."""
        # _fetch_price_precision already populated _lot_size_cache at init
        init_call_count = mock_pybit_client.get_instruments_info.call_count

        lot_size = order_executor.get_lot_size()
        assert lot_size["min_qty"] == 0.001

        # bybit reports minNotionalValue in the SAME lotSizeFilter it already reads.
        # It was discarded, so the SLTP path submitted sub-minimum orders (#414).
        assert lot_size["min_notional"] == 5.0
        assert lot_size["qty_step"] == 0.001

        # Should use cache from init, no additional API call
        lot_size2 = order_executor.get_lot_size()
        assert lot_size2 is lot_size
        assert mock_pybit_client.get_instruments_info.call_count == init_call_count

    def test_get_lot_size_fallback_on_failure(self, order_executor, mock_pybit_client):
        """get_lot_size must fall back to defaults if API fails."""
        order_executor._lot_size_cache = None
        mock_pybit_client.get_instruments_info = MagicMock(side_effect=Exception("API down"))
        lot_size = order_executor.get_lot_size()
        assert lot_size["min_qty"] == 0.001
        assert lot_size["qty_step"] == 0.001

    def test_get_lot_size_validates_retcode(self, order_executor, mock_pybit_client):
        """get_lot_size must fall back to defaults on non-zero retCode."""
        order_executor._lot_size_cache = None
        mock_pybit_client.get_instruments_info = MagicMock(return_value={
            "retCode": 10001,
            "retMsg": "Invalid parameter",
            "result": {"list": []},
        })
        lot_size = order_executor.get_lot_size()
        assert lot_size["min_qty"] == 0.001
        assert lot_size["qty_step"] == 0.001

    def test_close_position_hedge_both_sides(self, mock_pybit_client):
        """close_position in hedge mode must close both long and short sides."""
        from torchtrade.envs.live.bybit.order_executor import (
            BybitFuturesOrderClass, PositionMode,
        )

        mock_pybit_client.get_positions = MagicMock(return_value={
            "retCode": 0,
            "result": {"list": [
                {
                    "symbol": "BTCUSDT", "size": "0.002", "side": "Buy",
                    "avgPrice": "50000.0", "markPrice": "50100.0",
                    "unrealisedPnl": "0.2", "leverage": "10",
                    "tradeMode": "1", "liqPrice": "45000.0", "positionValue": "100.2",
                },
                {
                    "symbol": "BTCUSDT", "size": "0.001", "side": "Sell",
                    "avgPrice": "51000.0", "markPrice": "50100.0",
                    "unrealisedPnl": "0.9", "leverage": "10",
                    "tradeMode": "1", "liqPrice": "56000.0", "positionValue": "50.1",
                },
            ]},
        })

        executor = BybitFuturesOrderClass(
            symbol="BTCUSDT",
            position_mode=PositionMode.HEDGE,
            client=mock_pybit_client,
        )
        success = executor.close_position()
        assert success is True
        assert mock_pybit_client.place_order.call_count == 2

        # Verify both sides were closed with correct parameters
        calls = mock_pybit_client.place_order.call_args_list
        sides_closed = {c[1]["side"] for c in calls}
        assert sides_closed == {"Sell", "Buy"}  # Sell closes long, Buy closes short

    @pytest.mark.parametrize("ret_code,expected", [
        (0, True),
        (110007, False),
    ], ids=["success", "rejected"])
    def test_close_position_validates_retcode_per_leg(self, order_executor, mock_pybit_client, ret_code, expected):
        """close_position must validate retCode per close leg and reflect in return value."""
        mock_pybit_client.place_order = MagicMock(return_value={
            "retCode": ret_code,
            "retMsg": "OK" if ret_code == 0 else "Insufficient balance",
            "result": {},
        })
        success = order_executor.close_position()
        assert success is expected

    @pytest.mark.parametrize("ret_code,expected", [
        (0, True),
        (110001, False),
    ], ids=["success", "rejected"])
    def test_cancel_open_orders_validates_retcode(self, order_executor, mock_pybit_client, ret_code, expected):
        """cancel_open_orders must validate retCode from cancel_all_orders response."""
        mock_pybit_client.cancel_all_orders = MagicMock(return_value={
            "retCode": ret_code,
            "retMsg": "OK" if ret_code == 0 else "Order not found",
        })
        result = order_executor.cancel_open_orders()
        assert result is expected

    def test_get_status_validates_retcode(self, order_executor, mock_pybit_client):
        """A non-zero retCode is a failed call, not an empty account (#270).

        Reporting None here would let the env trade as though it were flat while a
        real position sits on the exchange.
        """
        mock_pybit_client.get_positions = MagicMock(return_value={
            "retCode": 10001,
            "retMsg": "Invalid parameter",
            "result": {"list": []},
        })
        status = order_executor.get_status()
        assert status["position_status"] is POSITION_UNKNOWN


    def test_the_lazy_lot_size_fetch_also_reports_the_notional_floor(
        self, order_executor, mock_pybit_client
    ):
        """bybit caches the lot size TWICE: once opportunistically in
        `_fetch_price_precision` at construction, and once lazily in `get_lot_size` when
        that first call threw.

        The lazy path is taken precisely when the venue was flaky at startup -- so a floor
        of 0.0 there fails open exactly when you most want it. Mutating only the lazy site
        survived the whole suite, because every test reaches the init path.
        """
        order_executor._lot_size_cache = None          # force the lazy path
        lot = order_executor.get_lot_size()
        assert lot["min_notional"] == 5.0, (
            "the lazy fetch reports no notional floor; after a startup failure bybit "
            "would submit sub-minimum orders with nothing to refuse them"
        )
