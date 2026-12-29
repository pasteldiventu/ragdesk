"""Load the FastAPI documentation (MIT licensed) into a running ragdesk API.

    python scripts/load_fastapi_docs.py --api-url http://localhost:8000 --limit 50

Downloads the English docs from the FastAPI repository on GitHub and sends each page to
POST /documents. The worker then chunks and embeds them in the background.
"""

import argparse
import io
import re
import sys
import tarfile

import httpx

TARBALL = "https://codeload.github.com/fastapi/fastapi/tar.gz/refs/heads/{ref}"
DOCS_PREFIX = "docs/en/docs/"
SITE = "https://fastapi.tiangolo.com/"
SKIP = {"release-notes.md", "external-links.md", "fastapi-people.md", "management-tasks.md"}

_INCLUDE = re.compile(r"^\{\*.*\*\}$", re.MULTILINE)  # mkdocs code-include markers
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


def page_url(path: str) -> str:
    slug = path.removesuffix(".md")
    slug = slug.removesuffix("index").rstrip("/")
    return SITE + (slug + "/" if slug else "")


def clean(markdown: str) -> str:
    return _INCLUDE.sub("", _COMMENT.sub("", markdown)).strip()


def title_of(markdown: str, fallback: str) -> str:
    for line in markdown.splitlines():
        if line.startswith("# "):
            return re.sub(r"\s*\{.*\}\s*$", "", line[2:]).strip()[:300] or fallback
    return fallback


def iter_pages(ref: str):
    with httpx.Client(timeout=120, follow_redirects=True) as client:
        response = client.get(TARBALL.format(ref=ref))
        response.raise_for_status()
    with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:gz") as archive:
        for member in archive.getmembers():
            # Paths look like "fastapi-master/docs/en/docs/tutorial/path-params.md".
            _, _, inner = member.name.partition("/")
            if not (member.isfile() and inner.startswith(DOCS_PREFIX) and inner.endswith(".md")):
                continue
            path = inner.removeprefix(DOCS_PREFIX)
            if path in SKIP:
                continue
            extracted = archive.extractfile(member)
            if extracted is None:
                continue
            content = clean(extracted.read().decode("utf-8", errors="replace"))
            if len(content) >= 200:
                yield path, content


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--ref", default="master", help="FastAPI git branch to download")
    parser.add_argument("--limit", type=int, default=0, help="Stop after N pages (0 = all)")
    args = parser.parse_args()

    sent = 0
    with httpx.Client(base_url=args.api_url, timeout=30) as api:
        for path, content in sorted(iter_pages(args.ref)):
            body = {"title": title_of(content, path), "content": content, "source": page_url(path)}
            api.post("/documents", json=body).raise_for_status()
            sent += 1
            print(f"queued {path}")
            if args.limit and sent >= args.limit:
                break
    print(f"{sent} pages queued. Check progress with GET /documents.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
