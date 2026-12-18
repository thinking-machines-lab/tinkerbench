
import dataclasses
import inspect
import runpy
import sys

ROOT = "/opt/tinker-proxy"
LAUNCHERS = (ROOT + "/gw_launch.py", ROOT + "/proxy.py")

if len(sys.argv) < 2 or sys.argv[1] not in LAUNCHERS:
    sys.exit(f"tb_gw_launch.py: the first argument must be one of {LAUNCHERS}, not {sys.argv[1:2]}")

sys.path.insert(0, ROOT)
from gateway import counting as _counting  # noqa: E402
from gateway import meter as _meter

_close = getattr(_meter.Meter, "_close", None)
_params = list(inspect.signature(_close).parameters.values()) if callable(_close) else []
if [(p.name, p.default) for p in _params] != [("self", inspect.Parameter.empty), ("r", inspect.Parameter.empty),
                                               ("settled", False)]:
    sys.exit(f"tb_gw_launch.py: gateway.meter.Meter._close is not (self, r, settled=False): {_params}; not started")
if not dataclasses.is_dataclass(_counting.Compute) or "payload" not in {
    f.name for f in dataclasses.fields(_counting.Compute)
}:
    sys.exit("tb_gw_launch.py: gateway.counting.Compute has no dataclass field 'payload'; not started")


def _close_without_body(self, r, settled=False):
    job = r.job
    if job is not None and getattr(job, "payload", None) is not None:
        r.job = dataclasses.replace(job, payload=None)
    return _close(self, r, settled)


_meter.Meter._close = _close_without_body

launcher = sys.argv[1]
sys.argv = [launcher, *sys.argv[2:]]
runpy.run_path(launcher, run_name="__main__")
