"""List the Gemini models this Vertex project can call (free: no tokens are used).

    SEARCHLIGHT_VERTEX_PROJECT=<id> GOOGLE_APPLICATION_CREDENTIALS=<adc.json> \
        uv run python scripts/list_models.py
"""

from __future__ import annotations

from searchlight.live.llm import make_client


def main() -> None:
    client = make_client()
    names = sorted(
        m.name.split("/")[-1]
        for m in client.models.list()
        if m.name and "gemini" in m.name and "flash" in m.name
    )
    print("\n".join(names) or "no Gemini Flash models visible to this project")


if __name__ == "__main__":
    main()
