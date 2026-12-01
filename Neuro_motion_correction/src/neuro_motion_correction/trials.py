"""Read a completed correction as a trial and reuse its settings on another recording."""

from dataclasses import dataclass
import json
from pathlib import Path

from .pipeline import correct
from .registration import Settings


RETIRED = {"rigid": "Whole-frame translation", "piecewise-rigid": "Whole-frame → local patches"}


@dataclass(frozen=True)
class Trial:
    path: Path
    recording: str
    settings: Settings
    targets: tuple[str, ...]
    reference: str | None
    span: str
    qc: str
    valid_area: float
    fallback: int | str
    stages: tuple[Settings, ...] = ()

    @property
    def review_only(self):
        return self.settings.method in RETIRED

    @property
    def method_label(self):
        if self.review_only:
            return f"{RETIRED[self.settings.method]} (review only)"
        return " → ".join(s.pipeline.label for s in self.stages) if self.stages else self.settings.pipeline.label

    @classmethod
    def load(cls, path):
        path = Path(path).resolve()
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("format") != "neuro-imaging-tools.motion" or data.get("version") not in (1, 2):
            raise ValueError("Select a Neuro Motion Correction motion.json file.")
        try:
            stages = ()
            if data["version"] == 2:
                if data["workflow"] != "sequence" or len(data["stage_settings"]) < 2:
                    raise ValueError("Invalid ordered sequence.")
                stages = tuple(Settings(**entry) for entry in data["stage_settings"])
                for stage in stages:
                    stage.validate()
                settings = stages[0]
            else:
                settings = Settings(**data["settings"])
                if settings.method not in RETIRED:
                    settings.validate()
            channels = data["channels"]
            targets = tuple(channel["channel"] for channel in channels)
            reference = data["reference_channel"]
            start, end = data["selected_range"]
            qc = []
            fallback = 0
            for ch, transform in data["transforms"].items():
                count = transform["frames_with_identity_fallback"]
                fallback = fallback + count if isinstance(fallback, int) and count is not None else "—"
                pair = transform.get("mean_correlation_before_after")
                qc.append(f"{ch} {pair[0]:.3f} → {pair[1]:.3f}" if pair else f"{ch} —")
            return cls(path, data["recording"], settings, targets, reference, f"{start}–{end or 'end'}",
                       ", ".join(qc), min(c["common_valid_fraction"] for c in channels), fallback, stages)
        except (KeyError, TypeError, IndexError, ValueError) as exc:
            raise ValueError(f"Cannot read trial settings or QC from {path.name}: {exc}") from exc

    def apply(self, tracks, destination, *, index_pairing=False, **callbacks):
        if self.review_only:
            raise ValueError(f"{self.method_label}. Choose a current method to run a new trial.")
        tracks = list(tracks)
        required = set(self.targets)
        if self.reference is not None:
            required.add(self.reference)
        missing = required.difference(t.channel for t in tracks)
        if missing:
            raise ValueError("Missing trial channel(s): " + ", ".join(sorted(missing)))
        return correct(tracks, self.targets, destination, reference=self.reference, settings=self.settings,
                       index_pairing=index_pairing, settings_from_trial=self.path, stages=self.stages or None, **callbacks)
