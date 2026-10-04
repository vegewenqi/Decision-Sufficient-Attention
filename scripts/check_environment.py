"""Load the installed numerical libraries and actually solve with both backends."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import casadi as ca
import numpy as np
import osqp
import scipy.sparse as sparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    qp = osqp.OSQP()
    qp.setup(P=sparse.csc_matrix([[2.0]]), q=np.array([-4.0]),
             A=sparse.csc_matrix([[1.0]]), l=np.array([-5.0]), u=np.array([5.0]),
             verbose=False, eps_abs=1e-9, eps_rel=1e-9)
    qp_result = qp.solve(raise_error=True)
    if qp_result.info.status != "solved" or abs(qp_result.x[0] - 2.0) > 1e-6:
        raise RuntimeError("OSQP smoke solve failed")
    x = ca.SX.sym("x")
    nlp = ca.nlpsol("environment_smoke", "ipopt", {"x": x, "f": (x - 2) ** 2},
                   {"print_time": False, "ipopt.print_level": 0, "ipopt.sb": "yes"})
    nlp_result = nlp(x0=0.0, lbx=-5.0, ubx=5.0)
    if not nlp.stats()["success"] or abs(float(nlp_result["x"]) - 2.0) > 1e-6:
        raise RuntimeError("CasADi/IPOPT smoke solve failed")
    derivative = ca.Function("derivative_smoke", [x], [ca.jacobian(x ** 3, x)])
    if abs(float(derivative(2.0)) - 12.0) > 1e-12:
        raise RuntimeError("CasADi automatic differentiation smoke failed")
    report = {
        "python": platform.python_version(), "executable": sys.executable,
        "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("numpy", "scipy", "osqp", "casadi", "matplotlib", "pandas", "pytest")},
        "osqp": {"status": qp_result.info.status, "solution": float(qp_result.x[0])},
        "ipopt": {"status": nlp.stats()["return_status"], "solution": float(nlp_result["x"])},
        "automatic_differentiation": "passed",
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
