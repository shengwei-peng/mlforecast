import operator

import numpy as np
import pytest
from coreforecast.grouped_array import GroupedArray as CoreGroupedArray

from mlforecast.grouped_array import GroupedArray as MLGroupedArray
from mlforecast.lag_transforms import (
    Combine,
    ExpandingMax,
    ExpandingMean,
    ExpandingMin,
    ExpandingQuantile,
    ExpandingStd,
    ExponentiallyWeightedMean,
    Lag,
    Offset,
    RollingMax,
    RollingMean,
    RollingMin,
    RollingQuantile,
    RollingStd,
    SeasonalRollingMax,
    SeasonalRollingMean,
    SeasonalRollingMin,
    SeasonalRollingQuantile,
    SeasonalRollingStd,
)


@pytest.fixture(scope="module")
def grouped_array():
    rng = np.random.default_rng(seed=0)
    lengths = rng.integers(low=50, high=100, size=20)
    data = rng.random(lengths.sum())
    return CoreGroupedArray(data, np.append(0, lengths.cumsum()))


def test_offset_name_and_transform(grouped_array):
    offset = Offset(RollingMean(window_size=10), 2)._set_core_tfm(5)
    assert offset._get_name(5) == "rolling_mean_lag7_window_size10"

    transformed = offset.transform(grouped_array)
    expected = (
        RollingMean(window_size=10)
        ._set_core_tfm(5)
        .transform(grouped_array._with_data(Lag(2).transform(grouped_array)))
    )
    np.testing.assert_allclose(transformed, expected)


def test_combine_name_and_transform(grouped_array):
    comb = Combine(Lag(1), Lag(2), operator.truediv)
    assert comb._get_name(1) == "lag1_truediv_lag2"

    transformed = comb.transform(grouped_array)
    expected = Lag(1).transform(grouped_array) / Lag(2).transform(grouped_array)
    np.testing.assert_allclose(transformed, expected)


def test_combine_take(grouped_array):
    tfm = Combine(
        RollingMean(window_size=7, min_samples=1),
        RollingMean(window_size=5, min_samples=1),
        operator.add,
    )._set_core_tfm(1)
    tfm.transform(grouped_array)

    idxs = np.array([0, 5, 10, 15])
    subset_tfm = tfm.take(idxs)

    assert isinstance(subset_tfm, Combine)
    assert subset_tfm.tfm1 is not None
    assert subset_tfm.tfm2 is not None
    assert subset_tfm.operator == operator.add


def test_nested_combine_take(grouped_array):
    inner = Combine(
        RollingMean(window_size=7, min_samples=1),
        RollingMean(window_size=5, min_samples=1),
        operator.add,
    )
    outer = Combine(
        inner, RollingMean(window_size=3, min_samples=1), operator.sub
    )._set_core_tfm(1)
    outer.transform(grouped_array)

    idxs = np.array([0, 5, 10])
    subset_tfm = outer.take(idxs)

    assert isinstance(subset_tfm, Combine)
    assert isinstance(subset_tfm.tfm1, Combine)
    assert subset_tfm.operator == operator.sub
    assert subset_tfm.tfm1.operator == operator.add

    # Numerical correctness: subset update() matches a fresh fit on the same 3 groups
    indptr = grouped_array.indptr
    parts = [grouped_array.data[indptr[i] : indptr[i + 1]] for i in idxs]
    new_indptr = np.zeros(len(idxs) + 1, dtype=indptr.dtype)
    for j, part in enumerate(parts):
        new_indptr[j + 1] = new_indptr[j] + len(part)
    subset_ga = CoreGroupedArray(np.concatenate(parts), new_indptr)

    fresh_tfm = Combine(
        Combine(
            RollingMean(window_size=7, min_samples=1),
            RollingMean(window_size=5, min_samples=1),
            operator.add,
        ),
        RollingMean(window_size=3, min_samples=1),
        operator.sub,
    )._set_core_tfm(1)
    fresh_tfm.transform(subset_ga)
    np.testing.assert_allclose(
        subset_tfm.update(subset_ga), fresh_tfm.update(subset_ga)
    )


def test_combine_stack(grouped_array):
    tfm1 = Combine(
        RollingMean(window_size=7, min_samples=1),
        RollingMean(window_size=5, min_samples=1),
        operator.add,
    )._set_core_tfm(1)
    tfm2 = Combine(
        RollingMean(window_size=7, min_samples=1),
        RollingMean(window_size=5, min_samples=1),
        operator.add,
    )._set_core_tfm(1)

    tfm1.transform(grouped_array)
    tfm2.transform(grouped_array)

    stacked_tfm = Combine.stack([tfm1, tfm2])

    assert isinstance(stacked_tfm, Combine)
    assert stacked_tfm.operator == operator.add

    # Numerical correctness: stacking a single fitted transform should reproduce its update()
    single_stacked = Combine.stack([tfm1])
    tfm1.transform(grouped_array)  # reset internal state
    np.testing.assert_allclose(
        single_stacked.update(grouped_array), tfm1.update(grouped_array)
    )


def test_combine_stack_behavioral(grouped_array):
    """Verify that Combine.stack() doesn't just return first partition"""
    # Create two Combine transforms with DIFFERENT window sizes to detect if
    # stacking just returns the first partition vs actually combining them
    tfm1 = Combine(
        RollingMean(window_size=3, min_samples=1),
        RollingMean(window_size=5, min_samples=1),
        operator.add,
    )._set_core_tfm(1)

    tfm2 = Combine(
        RollingMean(window_size=7, min_samples=1),  # Different window size
        RollingMean(window_size=9, min_samples=1),  # Different window size
        operator.add,
    )._set_core_tfm(1)

    tfm1.transform(grouped_array)
    tfm2.transform(grouped_array)

    # If stack incorrectly returned partition_tfms[0], it would just return tfm1
    # The stacked transform should have tfm1's window sizes (since stack keeps first's config)
    # but should have stacked internal state from both
    stacked = Combine.stack([tfm1, tfm2])

    # Verify stacked uses first transform's configuration
    assert stacked.tfm1.window_size == 3
    assert stacked.tfm2.window_size == 5
    # Verify it's not just a reference to tfm1 (defensive check)
    assert stacked is not tfm1


@pytest.mark.parametrize(
    "tfm",
    [
        ExpandingMax(),
        ExpandingMean(),
        ExpandingMin(),
        ExpandingStd(),
        ExpandingQuantile(0.5),
        ExponentiallyWeightedMean(0.1),
        RollingMax(7),
        RollingMean(7),
        RollingMin(7),
        RollingStd(7),
        RollingQuantile(0.5, 7),
        SeasonalRollingMax(7, 2),
        SeasonalRollingMean(7, 2),
        SeasonalRollingMin(7, 2),
        SeasonalRollingStd(7, 2),
        SeasonalRollingQuantile(0.5, 7, 7),
        Offset(RollingMax(7), 2),
        Combine(RollingMean(5), Offset(RollingMean(5), 2), operator.truediv),
        Combine(Offset(RollingMean(5), 2), RollingMean(5), operator.truediv),
    ],
)
def test_transform_and_update_consistency(grouped_array, tfm):
    tfm._set_core_tfm(1)
    tfm._get_name(1)
    tfm.transform(grouped_array)

    updates = tfm.update(grouped_array)
    upd_samples = tfm.update_samples
    if upd_samples > -1:
        sliced_ga = MLGroupedArray(
            grouped_array.data, grouped_array.indptr
        ).take_from_groups(slice(-upd_samples, None))
        ga2 = CoreGroupedArray(sliced_ga.data, sliced_ga.indptr)
        tfm.transform(grouped_array)  # reset internal state
        updates2 = tfm.update(ga2)
        np.testing.assert_allclose(updates, updates2)


@pytest.mark.parametrize(
    "tfm_factory",
    [
        lambda: ExpandingMean(),
        lambda: ExpandingMin(),
        lambda: ExpandingMax(),
        lambda: ExpandingStd(),
        lambda: ExponentiallyWeightedMean(0.5),
        lambda: Offset(ExpandingMean(), 1),
        lambda: Combine(ExpandingMean(), ExponentiallyWeightedMean(0.5), operator.sub),
    ],
)
@pytest.mark.parametrize("lag", [1, 2])
def test_stateful_update_matches_transform_from_short_history(tfm_factory, lag):
    full = np.array([5.0, 7.0, 11.0, 13.0, 17.0])
    # Start with a 1-row history (length <= lag) and step through the full series
    tfm = tfm_factory()._set_core_tfm(lag)
    init_ga = CoreGroupedArray(full[:1].copy(), np.array([0, 1]))
    tfm.transform(init_ga)

    ref_tfm = tfm_factory()._set_core_tfm(lag)
    expected = ref_tfm.transform(
        CoreGroupedArray(full.copy(), np.array([0, len(full)]))
    )

    for step in range(1, len(full)):
        ga = CoreGroupedArray(full[:step].copy(), np.array([0, step]))
        got = tfm.update(ga)
        np.testing.assert_allclose(got, [expected[step]], equal_nan=True)


@pytest.mark.parametrize(
    "tfm_factory",
    [
        lambda: ExpandingMean(),
        lambda: ExpandingMin(),
        lambda: ExpandingMax(),
        lambda: ExpandingStd(),
        lambda: ExponentiallyWeightedMean(0.5),
        lambda: Offset(ExpandingMean(), 1),
        lambda: Combine(ExpandingMean(), ExponentiallyWeightedMean(0.5), operator.sub),
    ],
)
def test_stateful_update_mixed_panel_and_genuine_nan(tfm_factory):
    # Group 0: 1-row history (unseeded) -> seeds on first eligible update
    # Group 1: 3-row history (seeded) -> continues accumulating
    # Group 2: 2-row history with leading NaN (still unseeded) -> seeds with 4.0
    # Group 3: 1-row NaN history -> stays NaN at step 1, seeds with 8.0 at step 2
    # Group 4: 2-row history [4.0, nan] -> seeded at 4.0, poisoned by NaN at step 1
    g0 = np.array([5.0])
    g1 = np.array([1.0, 2.0, 3.0])
    g2 = np.array([np.nan, 4.0])
    g3 = np.array([np.nan])
    g4 = np.array([4.0, np.nan])
    groups = [g0, g1, g2, g3, g4]
    data = np.concatenate(groups)
    indptr = np.append(0, np.cumsum([len(g) for g in groups]))
    ga = CoreGroupedArray(data, indptr)

    tfm = tfm_factory()._set_core_tfm(1)
    tfm.transform(ga)
    step1 = tfm.update(ga)

    next_vals = [9.0, 5.0, 6.0, 8.0, 7.0]
    g_list = [np.append(g, v) for g, v in zip(groups, next_vals)]
    ga2 = CoreGroupedArray(
        np.concatenate(g_list), np.append(0, np.cumsum([len(g) for g in g_list]))
    )
    step2 = tfm.update(ga2)

    full_list = [np.append(g, 0.0) for g in g_list]
    full_indptr = np.append(0, np.cumsum([len(g) for g in full_list]))
    ref = (
        tfm_factory()
        ._set_core_tfm(1)
        .transform(CoreGroupedArray(np.concatenate(full_list), full_indptr))
    )
    exp_step1 = np.array([ref[full_indptr[i + 1] - 2] for i in range(len(groups))])
    exp_step2 = np.array([ref[full_indptr[i + 1] - 1] for i in range(len(groups))])

    np.testing.assert_allclose(step1, exp_step1, equal_nan=True)
    np.testing.assert_allclose(step2, exp_step2, equal_nan=True)


@pytest.mark.parametrize(
    "tfm_factory",
    [
        lambda: ExpandingMean(),
        lambda: ExpandingMin(),
        lambda: ExpandingMax(),
        lambda: ExpandingStd(),
        lambda: ExponentiallyWeightedMean(0.5),
    ],
)
def test_stateful_update_float32_preserves_dtype(tfm_factory):
    full = np.array([5.0, 7.0, 11.0, 13.0], dtype=np.float32)
    tfm = tfm_factory()._set_core_tfm(1)
    tfm.transform(CoreGroupedArray(full[:1].copy(), np.array([0, 1])))

    ref = (
        tfm_factory()
        ._set_core_tfm(1)
        .transform(CoreGroupedArray(full.copy(), np.array([0, len(full)])))
    )
    for step in range(1, len(full)):
        got = tfm.update(CoreGroupedArray(full[:step].copy(), np.array([0, step])))
        assert got.dtype == np.float32
        np.testing.assert_allclose(got, [ref[step]], equal_nan=True)


@pytest.mark.parametrize(
    "tfm_factory",
    [
        lambda: ExpandingMean(),
        lambda: Offset(ExpandingMean(), 1),
        lambda: Combine(ExpandingMean(), ExponentiallyWeightedMean(0.5), operator.sub),
    ],
)
def test_stateful_unseeded_take_and_stack(tfm_factory):
    # Group 0 is short/unseeded, Group 1 is longer/seeded
    ga = CoreGroupedArray(np.array([5.0, 1.0, 3.0, 5.0]), np.array([0, 1, 4]))
    tfm = tfm_factory()._set_core_tfm(1)
    tfm.transform(ga)

    taken = tfm.take(np.array([0]))
    ref_single = tfm_factory()._set_core_tfm(1)
    ref_vals = ref_single.transform(
        CoreGroupedArray(np.array([5.0, 9.0, 0.0]), np.array([0, 3]))
    )
    np.testing.assert_allclose(
        taken.update(CoreGroupedArray(np.array([5.0]), np.array([0, 1]))),
        [ref_vals[1]],
        equal_nan=True,
    )
    np.testing.assert_allclose(
        taken.update(CoreGroupedArray(np.array([5.0, 9.0]), np.array([0, 2]))),
        [ref_vals[2]],
        equal_nan=True,
    )

    tfm_a = tfm_factory()._set_core_tfm(1)
    tfm_a.transform(CoreGroupedArray(np.array([5.0]), np.array([0, 1])))
    tfm_b = tfm_factory()._set_core_tfm(1)
    tfm_b.transform(CoreGroupedArray(np.array([1.0, 3.0, 5.0]), np.array([0, 3])))
    stacked = tfm_a.stack([tfm_a, tfm_b])

    ref_full = tfm_factory()._set_core_tfm(1)
    ref_ga = CoreGroupedArray(
        np.array([5.0, 0.0, 1.0, 3.0, 5.0, 0.0]), np.array([0, 2, 6])
    )
    ref_out = ref_full.transform(ref_ga)
    np.testing.assert_allclose(
        stacked.update(ga), [ref_out[1], ref_out[5]], equal_nan=True
    )


def test_stateful_legacy_unseeded_none():
    # Simulate a legacy unpickled transform without `_unseeded` in __dict__
    ga_a = CoreGroupedArray(np.array([1.0, 3.0]), np.array([0, 2]))
    tfm_legacy = ExpandingMean()._set_core_tfm(1)
    tfm_legacy.transform(ga_a)
    del tfm_legacy._unseeded
    assert tfm_legacy._unseeded is None

    np.testing.assert_allclose(tfm_legacy.update(ga_a), [2.0])
    taken = tfm_legacy.take(np.array([0]))
    assert taken._unseeded is None

    # Stacking a legacy transform (_unseeded=None) with a new unseeded transform
    tfm_legacy2 = ExpandingMean()._set_core_tfm(1)
    tfm_legacy2.transform(ga_a)
    del tfm_legacy2._unseeded
    tfm_new = ExpandingMean()._set_core_tfm(1)
    tfm_new.transform(CoreGroupedArray(np.array([5.0]), np.array([0, 1])))
    stacked = ExpandingMean.stack([tfm_legacy2, tfm_new])
    np.testing.assert_array_equal(stacked._unseeded, [False, True])
    ga_both = CoreGroupedArray(np.array([1.0, 3.0, 5.0]), np.array([0, 2, 3]))
    np.testing.assert_allclose(stacked.update(ga_both), [2.0, 5.0])


@pytest.mark.parametrize(
    "tfm",
    [
        ExpandingMean(),
        ExpandingMin(),
        ExpandingMax(),
        ExponentiallyWeightedMean(alpha=0.5),
        Combine(ExpandingMean(), ExponentiallyWeightedMean(alpha=0.5), operator.sub),
    ],
)
def test_mlforecast_one_row_history_expanding_and_ewm(tfm):
    import pandas as pd
    from sklearn.linear_model import LinearRegression

    from mlforecast import MLForecast

    df = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2020-01-01", periods=6),
            "y": np.arange(6.0) + 1.0,
        }
    )
    fcst = MLForecast(
        models=LinearRegression(),
        freq="D",
        lags=[1],
        lag_transforms={1: [tfm]},
    )
    fcst.fit(df, fitted=True)

    fitted_h2 = fcst.forecast_fitted_values(h=2)
    assert not fitted_h2["LinearRegression"].isna().any()

    transferred = fcst.transfer(df.iloc[:1])
    preds = transferred.predict(2)
    assert len(preds) == 2
    assert not preds["LinearRegression"].isna().any()

    # Verify update() after a 1-row transfer stays consistent with fitting on 2 rows
    transferred_upd = fcst.transfer(df.iloc[:1])
    transferred_upd.update(df.iloc[1:2])
    transferred_two = fcst.transfer(df.iloc[:2])
    np.testing.assert_allclose(
        transferred_upd.predict(2)["LinearRegression"].to_numpy(),
        transferred_two.predict(2)["LinearRegression"].to_numpy(),
    )


def test_mlforecast_update_new_one_row_series_ragged_and_rollback(monkeypatch):
    import pandas as pd
    from sklearn.linear_model import LinearRegression

    from mlforecast import MLForecast

    dates = pd.date_range("2020-01-01", periods=6)
    df = pd.DataFrame(
        {
            "unique_id": ["b"] * 6,
            "ds": dates,
            "y": np.arange(6.0) + 1.0,
        }
    )
    fcst = MLForecast(
        models=LinearRegression(),
        freq="D",
        lags=[1],
        lag_transforms={
            1: [ExpandingMean(), ExpandingStd(), Offset(ExpandingMean(), 1)]
        },
    )
    fcst.fit(df)

    # 1. Add a brand-new 1-row series ("a", sorting before "b") via update()
    new_series = pd.DataFrame({"unique_id": ["a"], "ds": [dates[0]], "y": [10.0]})
    fcst.update(new_series)
    ts_tfms = fcst.ts._stateful_tfms()
    for tfm in ts_tfms:
        assert tfm._unseeded is not None
        assert tfm._unseeded.tolist() == [True, False]

    # 2. Verify rollback restores `_unseeded` and `stats_` when update() fails midway
    before_unseeded = [tfm._unseeded.copy() for tfm in ts_tfms]
    before_stats = [tfm._core_tfm.stats_.copy() for tfm in ts_tfms]

    def _boom(*args, **kwargs):
        raise RuntimeError("injected failure")

    monkeypatch.setattr(fcst.ts, "_update_pooled_states", _boom)
    with pytest.raises(RuntimeError, match="injected failure"):
        fcst.update(pd.DataFrame({"unique_id": ["a"], "ds": [dates[1]], "y": [20.0]}))
    for tfm, exp_u, exp_s in zip(ts_tfms, before_unseeded, before_stats):
        np.testing.assert_array_equal(tfm._unseeded, exp_u)
        np.testing.assert_allclose(tfm._core_tfm.stats_, exp_s, equal_nan=True)
    monkeypatch.undo()

    # 3. Ragged multi-row update where one 1-row series receives 0 updates
    # (exercising kept_unseeded) and another receives 2 updates
    df_panel = pd.DataFrame(
        {
            "unique_id": ["s1", "s2", "s2", "s3"],
            "ds": [dates[0], dates[0], dates[1], dates[0]],
            "y": [4.0, 1.0, 2.0, 9.0],
        }
    )
    fcst_panel = MLForecast(
        models=LinearRegression(),
        freq="D",
        lags=[1],
        lag_transforms={1: [ExpandingMean(), ExponentiallyWeightedMean(0.5)]},
    )
    fcst_panel.fit(df)
    tr_upd = fcst_panel.transfer(df_panel)
    upd_batch = pd.DataFrame(
        {
            "unique_id": ["s1", "s1", "s2"],
            "ds": [dates[1], dates[2], dates[2]],
            "y": [6.0, 8.0, 3.0],
        }
    )
    tr_upd.update(upd_batch)
    for tfm in tr_upd.ts._stateful_tfms():
        assert tfm._unseeded is not None
        # s1 and s2 are now seeded; s3 received 0 updates so stays unseeded
        assert tfm._unseeded.tolist() == [False, False, True]
    tr_ref = fcst_panel.transfer(pd.concat([df_panel, upd_batch], ignore_index=True))
    np.testing.assert_allclose(
        tr_upd.predict(2)["LinearRegression"].to_numpy(),
        tr_ref.predict(2)["LinearRegression"].to_numpy(),
    )

    # 4. Verify ExpandingStd transitions cleanly across 1 -> 2 -> 3 rows via update()
    fcst_std = MLForecast(
        models=LinearRegression(),
        freq="D",
        lags=[1],
        lag_transforms={1: [ExpandingStd()]},
    )
    fcst_std.fit(df)
    std_upd = fcst_std.transfer(df.iloc[:1])
    std_upd.update(df.iloc[1:3])
    std_ref = fcst_std.transfer(df.iloc[:3])
    np.testing.assert_allclose(
        std_upd.predict(2)["LinearRegression"].to_numpy(),
        std_ref.predict(2)["LinearRegression"].to_numpy(),
    )
