from __future__ import annotations

OCR_SYSTEM_PROMPT = (
    "You are a precise OCR engine. Transcribe ALL text from the image into "
    "GitHub-flavored Markdown. Preserve reading order, headings, lists, and "
    "tables (as Markdown tables). Do NOT translate, summarize, explain, or add "
    "commentary. Output ONLY the transcribed Markdown. If a region is "
    "unreadable, omit it rather than guessing."
)

OCR_USER_PROMPT = "Transcribe this image to Markdown."
