# Changelog

## Unreleased

- TorchTrade requires PyTorch 2.11 or newer, TorchRL 0.15 (below 0.16), and TensorDict 0.15.2 (below 0.16). The `[llm]` extra requires vllm 0.20 or newer, because 0.17–0.19 pin torch 2.10. Hard target updates keep the TorchRL 0.13 cadence (a copy on step N+1, not N). IQL and discrete SAC ignore replay priority weights, which TorchRL 0.15 would otherwise apply when a prioritized buffer is on.
- OKX orders can carry a builder code in the `tag` field. TorchTrade may receive a share of OKX's net trading fee on those orders. You pay OKX's normal fee. The built-in code is the unapproved placeholder `TTPLACEHOLDER` and is not sent, including lookalikes such as `ttplaceholder`.
- Opt out with `fee_share=False` or `TORCHTRADE_OKX_FEE_SHARE=0`. `0`, `"false"`, `"no"`, and `"off"` (any case, surrounding whitespace ignored) also opt out. `TORCHTRADE_FEE_SHARE=0` opts out of every venue. An explicit `fee_share=True` in code overrides an opt-out environment variable. An unrecognized value raises `FeeShareFlagError` instead of leaving fee-share on.
- The first order that carries a real builder code logs a warning with how to opt out, once per process. A blank `TORCHTRADE_OKX_FEE_SHARE=` is invalid and raises. An invalid builder code is logged by length only.
- Bybit and Bitget broker codes are not sent. Their placeholders are `TTBYBITPLACEHOLDER` and `TTBITGETPLACEHOLDER`.
