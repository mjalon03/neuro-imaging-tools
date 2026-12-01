"""Build the pinned upstream Java plugins with an existing Fiji JDK."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen

SOURCES = {
    "StackReg": ("9ee280f372260b732dbe10aa8ad99a44cc72f7a5", "76c2b2af3063bc2b4d9ddcf8c6787b42bb21620d27ee0e2772e4514bcc0c0c27"),
    "TurboReg": ("2a392be144860ecc60c19ea266d99211496f334f", "5320cd60fa5fd9b4f878789db1b3a598f310d010612baacf17309052527134dc"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fiji", type=Path, default=Path("/Applications/Fiji"))
    parser.add_argument("--dest", type=Path, default=Path(".backends/stackreg"))
    args = parser.parse_args()
    jar = next((args.fiji / "jars").glob("ij-1*.jar"), None)
    javac = next((str(p) for p in (args.fiji / "java").rglob("javac*") if p.is_file()
                  and p.name in {"javac", "javac.exe"}), shutil.which("javac"))
    if not jar or not javac:
        parser.error("Specify --fiji with ImageJ ij-1*.jar and install a JDK with javac.")
    with TemporaryDirectory() as tmp:
        files = []
        for name, (revision, digest) in SOURCES.items():
            url = f"https://raw.githubusercontent.com/fiji/{name}/{revision}/src/main/java/{name}_.java"
            with urlopen(url, timeout=60) as response:
                source = response.read()
            if hashlib.sha256(source).hexdigest() != digest:
                raise ValueError(f"Source digest mismatch for {name}")
            path = Path(tmp) / f"{name}_.java"
            path.write_bytes(source)
            files.append(str(path))
        args.dest.mkdir(exist_ok=True, parents=True)
        subprocess.run([javac, "-cp", str(jar), "-d", str(args.dest), *files], check=True)


if __name__ == "__main__":
    main()
