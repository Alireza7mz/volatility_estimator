








TREE_FEATURES = [                  # 44
    # volatility: HAR levels and structure
    "har_d", "har_w", "har_m", "har_q", "har_ewma",
    "har_ts_dw", "har_ts_wm", "har_ts_mq",
    "har_c_w", "har_c_m",
    "neg_share_d", "neg_share_w",
    "jshare_d", "jshare_w", "jshare_m",
    "vol_of_vol_22d",
    # range and path shape (only after the range fix below)
    "range_log_1d", "range_log_5d", "range_to_sqrt_rv_1d", "range_rel_5d",
    # activity
    "act_log_1d", "act_log_5d", "act_log_22d", "act_std_22d_log",
    "tick_per_vol_1d", "tick_per_vol_5d",
    "rv_share_asia", "rv_share_london", "rv_share_ny",
    "rv_top3_share", "rv_max_share", "rv_tick_ratio",
    # liquidity
    "liq_spread_rel_1d", "liq_spread_rel_5d", "liq_depth_rel_1d", "liq_depth_rel_5d",
    "liq_spread_acc_1d_5d",
    "liq_spread_per_act_rel_1d", "liq_act_per_depth_rel_1d", "liq_spread_per_vol_rel_1d",
    "liq_quote_churn_rel_1d",
    "liq_max_gap_log_1d", "liq_gap_bars_1d",
    # calendar
    "target_dow",
]