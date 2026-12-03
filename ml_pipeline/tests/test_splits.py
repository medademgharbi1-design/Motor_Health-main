import numpy as np

from ml_pipeline.splits import blocked_purged_kfold, chronological_holdout

from .conftest import make_recordings

PURGE = 100


def _frame():
    return make_recordings(rows_per_class=2000).sort_values(["id_essai", "temps_s"]).reset_index(drop=True)


def test_holdout_tests_on_the_future_with_a_purge_gap():
    df = _frame()
    dev, test = chronological_holdout(df, test_fraction=0.2, purge=PURGE)
    assert set(dev).isdisjoint(test)
    for trial, group in df.groupby("id_essai"):
        idx = group.index.to_numpy()
        trial_dev = np.intersect1d(dev, idx)
        trial_test = np.intersect1d(test, idx)
        assert len(trial_test) == 400  # last 20 % of 2000 rows
        assert df.loc[trial_dev, "temps_s"].max() < df.loc[trial_test, "temps_s"].min()
        assert trial_test.min() - trial_dev.max() - 1 == PURGE  # rows dropped in between


def test_blocked_kfold_blocks_are_contiguous_and_purged():
    df = _frame()
    folds = blocked_purged_kfold(df, n_splits=5, purge=PURGE)
    assert len(folds) == 5
    validated = np.concatenate([val for _, val in folds])
    assert np.array_equal(np.sort(validated), np.arange(len(df)))  # every row validated once
    for train, val in folds:
        assert set(train).isdisjoint(val)
        for _, group in df.groupby("id_essai"):
            idx = group.index.to_numpy()
            v = np.intersect1d(val, idx)
            t = np.intersect1d(train, idx)
            assert np.array_equal(v, np.arange(v.min(), v.max() + 1))  # one contiguous block
            gaps = np.abs(t[:, None] - v[None, :]).min()
            assert gaps > PURGE  # no training row within PURGE samples of the block
