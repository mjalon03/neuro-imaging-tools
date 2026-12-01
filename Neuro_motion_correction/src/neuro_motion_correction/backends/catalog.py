"""Optional recording-level engines. Loading a trial never imports an engine."""
from dataclasses import dataclass
from pathlib import Path
import os
import sys


@dataclass(frozen=True)
class ExternalMethod:
    label: str
    engine: str
    group: str
    parameters: tuple = ()
    uses_template: bool = False

    def describe(self, settings):
        return [{"method": settings.method, "backend": self.engine,
                 "parameters": {p: getattr(settings, p) for p in self.parameters}}]


SHIFT = ("max_shift",)
PATCH = ("max_shift", "patch_size", "local_limit")
EXTERNAL = {
    "caiman-rigid": ExternalMethod("CaImAn rigid", "caiman", "Global", SHIFT),
    "suite2p-rigid": ExternalMethod("Suite2p rigid", "suite2p", "Global", SHIFT),
    "stackreg-rigid-body": ExternalMethod("StackReg rigid-body", "stackreg", "Global"),
    "caiman-piecewise": ExternalMethod("CaImAn / NoRMCorre piecewise-rigid", "caiman", "Local", PATCH),
    "suite2p-nonrigid": ExternalMethod("Suite2p nonrigid", "suite2p", "Local", PATCH),
    "patchwarp": ExternalMethod("PatchWarp affine", "patchwarp", "Local"),
    "sima-row": ExternalMethod("SIMA row-wise HMM", "sima", "Local", SHIFT),
    "pyflowreg": ExternalMethod("PyFlowReg dense flow", "pyflowreg", "Local", uses_template=True),
}


def runtime_dir():
    return Path(os.environ.get("NEURO_BACKEND_DIR", Path(sys.prefix).parent / ".backends"))


def interpreter(engine):
    override = os.environ.get("NEURO_" + engine.upper() + "_PYTHON")
    if override:
        return override
    home = runtime_dir() / engine
    candidates = ("Scripts/python.exe", "python.exe") if os.name == "nt" else ("bin/python",)
    return next((str(home / name) for name in candidates if (home / name).is_file()), sys.executable)


def missing_runtime(engine):
    from importlib.util import find_spec
    import shutil
    if engine == "patchwarp":
        source = Path(os.environ.get("PATCHWARP_HOME", runtime_dir() / "PatchWarp"))
        matlab = os.environ.get("NEURO_MATLAB", "matlab")
        if not shutil.which(matlab) and not list(Path("/Applications").glob("MATLAB*.app/bin/matlab")):
            return "requires MATLAB with Parallel Computing Toolbox"
        if not (source / "PatchWarp" / "patchwarp.m").is_file():
            return "set PATCHWARP_HOME to the authors’ repository"
    elif engine == "stackreg":
        home = Path(os.environ.get("FIJI_HOME", "/Applications/Fiji"))
        if not (os.environ.get("NEURO_STACKREG_CLASSPATH") or
                (runtime_dir() / "stackreg" / "StackReg_.class").is_file() or
                list((home / "plugins").glob("*StackReg*.jar"))):
            return "requires the StackReg and TurboReg Java plugins"
    else:
        exe = interpreter(engine)
        if not Path(exe).is_file():
            return f"cannot find configured interpreter {exe}"
        if exe == sys.executable and find_spec(engine) is None:
            return f"install {engine} or set NEURO_{engine.upper()}_PYTHON"
    return None
