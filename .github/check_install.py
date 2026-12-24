"""Run with python -I in a fresh, empty directory after installing the artifact."""

import json
import re
import subprocess
import sys
from importlib import import_module, metadata, util
from pathlib import Path

import numpy as np

import py_covx

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference"


def check_provider(plots):
    dist = metadata.distribution("py-covx")
    assert metadata.packages_distributions()["py_covx"] == ["py-covx"]
    origin = Path(py_covx.__file__).resolve()
    assert origin.is_relative_to(Path(sys.prefix).resolve()), origin
    assert origin == dist.locate_file("py_covx/__init__.py").resolve(), origin
    print("Testing", dist.version, origin, flush=True)
    # Allow only the standalone project's direct requirements, including extras.
    names = {re.match(r"[\w.-]+", req)[0].lower() for req in dist.requires}
    assert names == {"numpy", "pandas", "scipy", "contourpy", "matplotlib", "cycler"}, names
    if not plots:
        assert util.find_spec("matplotlib") is None and util.find_spec("cycler") is None
        import_module("contourpy")
        for module in ("py_covx.plots", "py_covx.ht.plots"):
            try:
                import_module(module)
            except ModuleNotFoundError as exc:
                assert exc.name in {"matplotlib", "cycler"} and "plots" in str(exc), exc
            else:
                raise AssertionError("Plot module loaded without the plots extra")


def check_reference():
    subprocess.run([
        sys.executable, "-I", REFERENCE / "harness.py", "run",
        "--inputs", REFERENCE / "inputs", "--out", "result.json",
        "--cases", "single_bin", "monthly",
    ], check=True)
    expected = json.loads((REFERENCE / "expected.json").read_bytes())["cases"]
    actual = json.loads(Path("result.json").read_bytes())["cases"]
    for case in ("single_bin", "monthly"):
        baseline = expected[case]["value"]
        result = actual[case]["value"]
        for solver in (("default", "powell", "nelder_mead") if case == "single_bin" else (None,)):
            ref = baseline[solver] if solver else baseline
            fit = result[solver] if solver else result
            for key in ("omni@10", "omni@100"):
                target = ref["returns"][key]
                value = fit["returns"][key]
                # Allow optimiser drift across SciPy versions and CPU architectures.
                np.testing.assert_allclose(value["analytic"], target["analytic"],
                                           rtol=0.05, equal_nan=False)
                quantiles = value["mc"]["quantiles"]
                assert 0 < quantiles["0.025"] < quantiles["0.5"] < quantiles["0.975"]
                np.testing.assert_allclose(quantiles["0.5"], target["mc"]["quantiles"]["0.5"],
                                           rtol=0.05, equal_nan=False)


def check_example():
    output = subprocess.check_output([
        sys.executable, "-I", ROOT / "examples/paired_example.py", "example", "--plots",
    ], text=True)
    print(output)
    assert "355 storm peaks" in output
    level = re.search(r"median of the maximum: ([\d.]+) m", output)
    point = re.search(r"Lock point: ([\d.]+) m, ([\d.]+) s. Contour: (\d+) vertices", output)
    assert level and point and int(point[3]) >= 3, output
    values = [float(level[1]), float(point[1]), float(point[2])]
    np.testing.assert_allclose(values, [8.5, 8.5, 10.7], rtol=0.1)
    for name in ("parameters.csv", "values.csv", "summary.json"):
        assert (Path("example/marginal") / name).stat().st_size > 0, name
    for name in ("marginal.png", "contour.png"):
        assert (Path("example") / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), name


if __name__ == "__main__":
    plots = sys.argv[1] == "[plots]"
    check_provider(plots)
    check_reference()
    if plots:
        check_example()
