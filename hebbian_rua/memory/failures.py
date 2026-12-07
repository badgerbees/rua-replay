from pydantic import JsonValue

from .models import FailureTag

_SIGNALS: dict[FailureTag, tuple[str, ...]] = {
    "reach": (
        "outside workspace",
        "out of reach",
        "unreachable",
        "workspace boundary",
        "joint limit",
    ),
    "jaw_width": ("jaw width", "maximum opening", "gripper opening out of range"),
    "wrist_orientation": (
        "orientation error",
        "orientation unreachable",
        "wrist limit",
        "jaw yaw error",
    ),
    "singularity": ("singularity", "singular configuration", "singular jacobian"),
    "collision": (
        "self-collision",
        "collision with",
        "table surface guard",
        "surface guard's limit",
        "inter-arm clearance",
    ),
}


def failure_tags(payload: JsonValue) -> list[FailureTag]:
    clues: list[str] = []

    def collect(item: JsonValue) -> None:
        if isinstance(item, dict):
            for key, value in item.items():
                if key in {"detail", "reason", "message"} and isinstance(value, str):
                    clues.append(value.casefold())
                elif isinstance(value, dict | list):
                    collect(value)
        elif isinstance(item, list):
            for value in item:
                collect(value)
        elif isinstance(item, str):
            clues.append(item.casefold())

    collect(payload)
    return [
        tag
        for tag, phrases in _SIGNALS.items()
        if any(phrase in clue for clue in clues for phrase in phrases)
    ]
