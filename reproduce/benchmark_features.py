"""Offline feature construction benchmark"""
from statistics import median
from time import perf_counter, process_time
import tracemalloc

import numpy as np
import pandas as pd

from reproduce_main_results import (
    build_features_shape, build_features_skew, build_features_spectral,
)


def measure(label, run, check):
    """Check a warm-up, three timed runs and a separate allocation pass."""
    reference = run()
    elapsed, cpu = [], []
    for _ in range(3):
        start = perf_counter()
        tick = process_time()
        result = run()
        cpu.append(process_time() - tick)
        elapsed.append(perf_counter() - start)
        check(result, reference)
    tracemalloc.start()
    try:
        result = run()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    check(result, reference)
    print(f"{label}: wall {median(elapsed)*1000:.2f} ms, "
          f"CPU {median(cpu)*1000:.2f} ms, Python peak {peak/2**20:.2f} MiB")
    return reference


def main():
    rng = np.random.default_rng(42)
    panel = pd.DataFrame(
        100 * np.exp(rng.normal(0, 0.01, (260, 12)).cumsum(axis=0)),
        index=pd.bdate_range("2015-01-01", periods=260),
    )
    spy, skew = panel[0], panel[1]
    cases = [
        ("Shape", lambda: build_features_shape(spy)),
        ("Shape+Skew", lambda: build_features_skew(spy, skew)),
        ("Shape+Skew+Spectral", lambda: build_features_spectral(spy, skew, panel.iloc[:, 2:])),
    ]
    previous = None
    for label, run in cases:
        frame = measure(label, run, pd.testing.assert_frame_equal)
        if frame.empty or not np.isfinite(frame.to_numpy()).all():
            raise ValueError(f"{label}: expected finite features")
        if previous is not None:
            pd.testing.assert_frame_equal(
                frame.loc[:, previous.columns], previous.loc[frame.index],
                check_freq=False,
            )
        print(f"  {len(frame)} dates, {len(frame.columns)} features")
        previous = frame


if __name__ == "__main__":
    main()
