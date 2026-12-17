"""Family-registered profiles (modelled on the UK police "Herbert Protocol" form).

A family fills this in *before* anything happens, so a search can start with one tap:
the description, a photo, and the places the person might head for (old home, former
workplace, place of worship) are already known. Stored locally as JSON; the photo never
leaves the server.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class PlaceOfInterest(BaseModel):
    label: str = Field(max_length=60)
    lat: float
    lon: float


class Profile(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    age: int | None = Field(None, ge=1, le=120)
    sex: Literal["male", "female"] | None = None
    height: str | None = Field(None, max_length=30)
    usual_clothing: str | None = Field(None, max_length=200)
    walking_aid: Literal["none", "cane", "walker"] = "none"
    language: str = Field("English", max_length=30)
    places: list[PlaceOfInterest] = Field(default_factory=list, max_length=12)
    notes: str | None = Field(None, max_length=500)


class Wearing(BaseModel):
    top_color: (
        Literal["black", "blue", "grey", "white", "brown", "green", "red", "other"] | None
    ) = None
    headwear: Literal["none", "cap", "hat", "beanie"] | None = None


def data_dir() -> Path:
    d = Path(os.environ.get("SEARCHLIGHT_DATA", "data/profiles"))
    d.mkdir(parents=True, exist_ok=True)
    return d


_ID = re.compile(r"^[0-9a-f]{12}$")


def _path(pid: str, suffix: str) -> Path:
    if not _ID.match(pid):
        raise KeyError(pid)
    return data_dir() / f"{pid}{suffix}"


def count() -> int:
    return sum(1 for _ in data_dir().glob("*.json"))


def save(profile: Profile, photo: bytes | None = None) -> str:
    pid = uuid.uuid4().hex[:12]
    _path(pid, ".json").write_text(profile.model_dump_json(indent=1))
    if photo:
        _path(pid, ".jpg").write_bytes(photo)
    return pid


def load(pid: str) -> Profile:
    p = _path(pid, ".json")
    if not p.exists():
        raise KeyError(pid)
    return Profile.model_validate(json.loads(p.read_text()))


def photo_path(pid: str) -> Path | None:
    p = _path(pid, ".jpg")
    return p if p.exists() else None


def engine_attrs(profile: Profile, wearing: Wearing) -> dict[str, str]:
    """Attributes the search engine matches witness descriptions against."""
    attrs: dict[str, str] = {"walking_aid": profile.walking_aid}
    if profile.sex:
        attrs["sex"] = profile.sex
    if profile.age is not None:
        attrs["age_band"] = (
            "75_plus"
            if profile.age >= 75
            else "60_74"
            if profile.age >= 60
            else "30_59"
            if profile.age >= 30
            else "under_30"
        )
    if wearing.top_color:
        attrs["top_color"] = wearing.top_color
    if wearing.headwear:
        attrs["headwear"] = wearing.headwear
    return attrs


def spoken_description(profile: Profile, wearing: Wearing) -> str:
    """What the phone agent says, e.g. "a man of 81 wearing a blue jacket and a cap,
    walks with a cane"."""
    who = {"male": "a man", "female": "a woman"}.get(profile.sex or "", "a person")
    age = f" of {profile.age}" if profile.age else ""
    bits = [f"{who}{age}"]
    if wearing.top_color and wearing.top_color != "other":
        bits.append(f"wearing a {wearing.top_color} jacket or top")
    if wearing.headwear and wearing.headwear != "none":
        bits.append(f"with a {wearing.headwear}")
    if profile.walking_aid != "none":
        bits.append(f"walks with a {profile.walking_aid}")
    if profile.height:
        bits.append(f"about {profile.height} tall")
    return ", ".join(bits)
