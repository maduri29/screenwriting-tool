# Third-Party Dependencies

ScriptBox ships as original application code under the [MIT License](./LICENSE).
It uses the following open-source libraries. All listed licenses are permissive
and compatible with MIT distribution.

| Package | License | Use in ScriptBox |
|---------|---------|------------------|
| [FastAPI](https://github.com/tiangolo/fastapi) | MIT | HTTP API server |
| [Uvicorn](https://github.com/encode/uvicorn) | BSD-3-Clause | ASGI server |
| [python-multipart](https://github.com/Kludex/python-multipart) | Apache-2.0 | PDF, image, and audio upload handling |
| [Pydantic](https://github.com/pydantic/pydantic) | MIT | Request/response models |
| [ReportLab](https://www.reportlab.com/devdocs/) | BSD-style | Screenplay PDF export |
| [pypdf](https://github.com/py-pdf/pypdf) | BSD-3-Clause | Screenplay PDF import parsing |
| [Pillow](https://github.com/python-pillow/Pillow) | MIT-CMU (HPND) | Image checks, LUT grading, video caption frames |
| [python-dotenv](https://github.com/theskumar/python-dotenv) | BSD-3-Clause | Loading `.env` configuration |
| [openai](https://github.com/openai/openai-python) | Apache-2.0 | OpenAI and xAI (OpenAI-compatible) API client |
| [yt-dlp](https://github.com/yt-dlp/yt-dlp) | Unlicense | Resolving YouTube streams for look references |
| [Courier Prime](https://github.com/quoteunquoteapps/CourierPrime) | SIL OFL 1.1 | Screenplay PDF font (bundled under `writing/fonts/`) |

## System tools (not bundled)

- **ffmpeg / ffprobe** — invoked as external programs for MP4 assembly, audio mixing, voice sample validation, and YouTube frame extraction. Installed via your OS package manager (and included in the Docker image).

## Frontend

- No React, Vue, jQuery, Bootstrap, or other third-party frontend frameworks.
- No CDN-hosted JavaScript anywhere in the app or documentation (all architecture diagrams are inline SVGs).
- UI fonts **Cormorant Garamond**, **Outfit**, and **JetBrains Mono** (SIL OFL 1.1) are loaded from Google Fonts.
- **Courier Prime** (SIL OFL 1.1) is bundled for PDF export — see `writing/fonts/OFL.txt`.

## External services (optional, user-configured)

OpenAI, xAI Grok, Pollinations, Google Programmable Search, YouTube, ElevenLabs, and BytePlus ModelArk (Seedance) are called only when you configure and invoke them. Their respective terms apply to your use of those services.

## User content

Scripts, likeness photos, and voice samples you supply remain your content. Only upload or import material you have the right to use. Never commit private drafts or media under `drafts/` to git.
