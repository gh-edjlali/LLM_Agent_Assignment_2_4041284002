"""Personalized children's story multi-agent system using AutoGen AgentChat + AvalAI."""
from __future__ import annotations
import argparse, asyncio, json, os, re, sys
from pathlib import Path
from typing import Any

from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

ROOT = Path(__file__).resolve().parent
PROMPTS = ROOT / "prompts"


def read_prompt(name: str) -> str:
    return (PROMPTS / name).read_text(encoding="utf-8")


def result_text(result: Any) -> str:
    """Extract the final assistant message text from AgentChat TaskResult."""
    for message in reversed(getattr(result, "messages", [])):
        content = getattr(message, "content", None)
        if isinstance(content, str) and content.strip():
            return content.strip()
    return str(result).strip()


def parse_editor_verdict(text: str) -> tuple[bool, str]:
    first = text.strip().splitlines()[0].strip().upper() if text.strip() else ""
    approved = first.startswith("APPROVED") or first.startswith("تأیید") or first.startswith("تایید")
    # Remove verdict marker; remaining text is actionable feedback/review.
    rest = "\n".join(text.strip().splitlines()[1:]).strip()
    return approved, rest or text.strip()


def compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


async def generate(data: dict[str, Any], log_path: Path | None = None) -> dict[str, Any]:
    api_key = os.getenv("AVALAI_API_KEY")
    if not api_key:
        raise RuntimeError("AVALAI_API_KEY is not set. Set it in your environment before running.")
    model_name = os.getenv("AVALAI_MODEL", "gpt-4o-mini")
    base_url = os.getenv("AVALAI_BASE_URL", "https://api.avalai.ir/v1")
    model_client = OpenAIChatCompletionClient(
        model=model_name, api_key=api_key, base_url=base_url,
        temperature=0.7,
    )
    log: list[dict[str, Any]] = []
    try:
        author = AssistantAgent("Author", model_client, system_message=read_prompt("author.md"))
        editor = AssistantAgent("Editor", model_client, system_message=read_prompt("editor.md"))
        storyteller = AssistantAgent("Storyteller", model_client, system_message=read_prompt("storyteller.md"))

        user_spec = compact(data)
        draft = result_text(await author.run(task=("Create the initial story from this request. Return only the story text.\n" + user_spec)))
        log.append({"agent": "Author", "stage": "initial_draft", "text": draft})
        best_story = draft
        last_review = ""
        approved = False

        # Initial review plus at most two writer revision rounds.
        for review_round in range(3):
            review = result_text(await editor.run(task=(
                f"Review round {review_round + 1}. Evaluate this story against the request.\n"
                f"REQUEST:\n{user_spec}\nSTORY:\n{best_story}\n"
                "Reply with first line exactly APPROVED or REVISE. If REVISE, give concise, concrete fixes."
            )))
            log.append({"agent": "Editor", "stage": f"review_{review_round + 1}", "text": review})
            approved, last_review = parse_editor_verdict(review)
            if approved:
                break
            if review_round >= 2:  # no more than two revision requests to Author
                break
            revised = result_text(await author.run(task=(
                "Revise your previous story using the editor's feedback. Preserve all user requirements. "
                "Return only the revised complete story.\nREQUEST:\n" + user_spec +
                "\nPREVIOUS STORY:\n" + best_story + "\nEDITOR FEEDBACK:\n" + last_review
            )))
            best_story = revised
            log.append({"agent": "Author", "stage": f"revision_{review_round + 1}", "text": revised})

        # Storyteller may improve oral flow but must not change plot, facts, safety, or ending.
        narrated = result_text(await storyteller.run(task=(
            "Convert this selected story into warm, vivid read-aloud prose. Do not alter plot, "
            "characters, lesson, events, or ending; do not add unsafe details. Return only story.\n"
            f"REQUEST:\n{user_spec}\nSELECTED STORY:\n{best_story}"
        )))
        log.append({"agent": "Storyteller", "stage": "read_aloud", "text": narrated})

        final_audit = result_text(await editor.run(task=(
            "Final audit of storyteller version. Check safety, age appropriateness, and whether it "
            "preserves the approved/selected story. First line exactly APPROVED or REVISE. "
            "If REVISE, provide a corrected safe version after a line 'SAFE_VERSION:'; if approved, "
            "give no rewrite.\nREQUEST:\n" + user_spec + "\nSELECTED STORY:\n" + best_story +
            "\nSTORYTELLER VERSION:\n" + narrated
        )))
        log.append({"agent": "Editor", "stage": "final_audit", "text": final_audit})
        first = final_audit.strip().splitlines()[0].upper() if final_audit.strip() else ""
        final_story = narrated
        if first.startswith("REVISE"):
            match = re.search(r"SAFE_VERSION:\s*(.*)", final_audit, flags=re.I | re.S)
            if match and match.group(1).strip():
                final_story = match.group(1).strip()
            else:
                # Conservative fallback: the editor-selected author version was already reviewed.
                final_story = best_story

        child = data.get("child", {})
        request = data.get("story_request", {})
        output = {
            "story_id": data.get("story_id", "story_001"),
            "title": extract_title(final_story, child.get("first_name", "")),
            "story": final_story,
            "moral": request.get("moral", request.get("theme", "")),
            "age_range": age_range(child.get("age")),
        }
        if log_path:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(compact(log), encoding="utf-8")
        return output
    finally:
        await model_client.close()


def extract_title(story: str, name: str) -> str:
    # Avoid inventing a title through another model call; use a short deterministic title.
    clean_name = str(name).strip()
    return f"ماجرای {clean_name}" if clean_name else "یک داستان دوست‌داشتنی"


def age_range(age: Any) -> str:
    try:
        a = int(age)
    except (TypeError, ValueError):
        return "6-8"
    if a <= 5: return "3-5"
    if a <= 8: return "6-8"
    if a <= 12: return "9-12"
    return "13+"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a personalized children's story with three AutoGen agents.")
    parser.add_argument("--input", required=True, help="Path to input JSON")
    parser.add_argument("--output", required=True, help="Path to output JSON")
    parser.add_argument("--log", default=str(ROOT / "logs" / "run.json"), help="Agent interaction log path")
    args = parser.parse_args()
    source = Path(args.input)
    target = Path(args.output)
    data = json.loads(source.read_text(encoding="utf-8"))
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = asyncio.run(generate(data, Path(args.log) if args.log else None))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
    target.write_text(compact(result), encoding="utf-8")
    print(f"Story written to {target}")

if __name__ == "__main__":
    main()
