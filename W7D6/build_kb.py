from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
KB = ROOT / "knowledge_base"
MANIFEST = KB / "manifest.json"
PAGES = {
    "01_get_started": "https://docs.docker.com/get-started/",
    "02_docker_overview": "https://docs.docker.com/get-started/docker-overview/",
    "03_container_tutorial": "https://docs.docker.com/learn/content/run-your-first-container/",
    "04_dockerfile_tutorial": "https://docs.docker.com/learn/content/write-your-first-dockerfile/",
    "05_dockerfile_reference": "https://docs.docker.com/reference/dockerfile/",
    "06_multistage_builds": "https://docs.docker.com/build/building/multi-stage/",
    "07_volumes": "https://docs.docker.com/engine/storage/volumes/",
    "08_bind_mounts": "https://docs.docker.com/engine/storage/bind-mounts/",
    "09_networking": "https://docs.docker.com/engine/network/",
    "10_compose": "https://docs.docker.com/compose/",
    "11_compose_quickstart": "https://docs.docker.com/compose/gettingstarted/",
}
HEADERS = {"User-Agent": "PHANTOMS-W7D6-KnowledgeBase/1.0 (educational project)"}


def extract_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for node in soup.select("script, style, nav, footer, header, aside, .feedback"):
        node.decompose()
    main = soup.select_one("main") or soup.select_one("article") or soup.body
    if main is None:
        return ""
    text = main.get_text("\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def main() -> int:
    KB.mkdir(parents=True, exist_ok=True)
    manifest = []
    session = requests.Session()
    session.headers.update(HEADERS)
    for name, url in PAGES.items():
        target = KB / f"{name}.md"
        response = session.get(url, timeout=30)
        response.raise_for_status()
        text = extract_text(response.text)
        if len(text) < 500:
            raise RuntimeError(f"Extracted content is unexpectedly short: {url}")
        body = f"# {name.replace('_', ' ').title()}\n\nSource: {url}\n\n{text}\n"
        target.write_text(body, encoding="utf-8")
        manifest.append({
            "id": name,
            "file": target.name,
            "url": url,
            "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
            "characters": len(body),
        })
        print(f"[OK] {target.name}: {len(body)} characters")
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Downloaded {len(manifest)} official Docker documentation pages.")
    print(f"[MANIFEST] {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
