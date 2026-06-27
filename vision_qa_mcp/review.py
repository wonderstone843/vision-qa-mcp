"""Vision QA review logic, powered by Claude vision.

Reviews a generated image against optional reference images and caller-supplied
character rules / style notes, scoring character accuracy, style consistency,
quality, and composition. Returns a structured verdict.

Generalized from a production pipeline: instead of pulling rules from a private
database, the caller passes `character_rules` and `style_notes` as text and
reference images as paths, so the same engine works for any project.
"""
import os
from pathlib import Path

import anthropic

from .images import image_block

# Default to the most capable model. Override with ANTHROPIC_MODEL — for a
# QA check that runs after every generation, claude-haiku-4-5 or
# claude-sonnet-4-6 are cheaper and usually plenty.
MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-opus-4-8")

SCENE_TYPE_RULES = {
    "solo": "Single-character portrait. Facing the camera is expected — do NOT flag it.",
    "portrait": "Single-character portrait. Facing the camera is expected — do NOT flag it.",
    "battle": "Characters should face EACH OTHER in dynamic action poses, not the camera.",
    "combat": "Characters should face EACH OTHER in dynamic action poses, not the camera.",
    "group": "Multiple characters; flexible composition. Focus on arrangement and visibility.",
    "action": "Dynamic movement expected; motion blur / speed lines are acceptable.",
    "interview": "Two characters at slight angles; an interviewer may hold a microphone.",
}

# Forced-tool schema — guarantees structured, parseable output.
QA_TOOL = {
    "name": "submit_qa",
    "description": "Submit the structured QA verdict for the reviewed image.",
    "input_schema": {
        "type": "object",
        "properties": {
            "character_accuracy": {"type": "integer", "description": "0-100: do characters match rules + references?"},
            "style_consistency": {"type": "integer", "description": "0-100: does render style/lighting match?"},
            "quality": {"type": "integer", "description": "0-100: resolution, artifacts, faces/hands."},
            "composition": {"type": "integer", "description": "0-100: framing appropriate for the scene type."},
            "issues": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "severity": {"type": "string", "enum": ["critical", "warning", "minor"]},
                        "category": {"type": "string", "enum": ["character", "style", "quality", "composition"]},
                        "description": {"type": "string"},
                        "recommendation": {"type": "string"},
                    },
                    "required": ["severity", "category", "description", "recommendation"],
                },
            },
            "notes": {"type": "string", "description": "One-line overall assessment."},
            "should_regenerate": {"type": "boolean"},
        },
        "required": [
            "character_accuracy", "style_consistency", "quality",
            "composition", "issues", "notes", "should_regenerate",
        ],
    },
}


def _build_prompt(character_rules, style_notes, scene_type):
    scene_rule = SCENE_TYPE_RULES.get((scene_type or "").lower(), "")
    sections = [
        "You are a strict QA specialist reviewing an AI-generated image for a production pipeline.",
        "Review the FIRST image (the generated image). If reference images follow, compare against them.",
    ]
    if character_rules:
        sections.append(f"CHARACTER RULES (must be followed exactly):\n{character_rules}")
    if style_notes:
        sections.append(f"EXPECTED STYLE:\n{style_notes}")
    if scene_rule:
        sections.append(f"SCENE TYPE — {scene_type}: {scene_rule}")
    sections.append(
        "Score each 0-100: character_accuracy, style_consistency, quality, composition. "
        "List issues with severity (critical/warning/minor), category, description, recommendation. "
        "If any CRITICAL rule is violated, mark a critical issue and set should_regenerate=true. "
        "Be strict about explicitly stated rules. Submit your verdict via the submit_qa tool."
    )
    return "\n\n".join(sections)


def review_image(
    image_path,
    reference_images=None,
    character_rules="",
    style_notes="",
    scene_type="group",
    pass_threshold=0.7,
):
    """Review one image and return a structured verdict dict."""
    if not Path(image_path).exists():
        return _error_result(f"Image not found: {image_path}")

    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    content = [
        {"type": "text", "text": _build_prompt(character_rules, style_notes, scene_type)},
        {"type": "text", "text": "GENERATED IMAGE TO REVIEW:"},
        image_block(image_path),
    ]
    refs = [r for r in (reference_images or []) if Path(r).exists()][:3]
    if refs:
        content.append({"type": "text", "text": f"REFERENCE IMAGES ({len(refs)}) — compare against these:"})
        for i, ref in enumerate(refs, 1):
            content.append({"type": "text", "text": f"Reference {i}: {Path(ref).name}"})
            content.append(image_block(ref))

    try:
        msg = client.messages.create(
            model=MODEL,
            max_tokens=2000,
            tools=[QA_TOOL],
            tool_choice={"type": "tool", "name": "submit_qa"},
            messages=[{"role": "user", "content": content}],
        )
    except anthropic.APIError as e:
        return _error_result(f"QA API call failed: {e}")

    data = next((b.input for b in msg.content if b.type == "tool_use"), None)
    if data is None:
        return _error_result("Model did not return a QA verdict.")

    scores = [
        data["character_accuracy"], data["style_consistency"],
        data["quality"], data["composition"],
    ]
    overall = sum(scores) / 400.0  # average of four 0-100 scores, normalized to 0-1
    issues = data.get("issues", [])
    has_critical = any(i.get("severity") == "critical" for i in issues)

    return {
        "passed": overall >= pass_threshold and not has_critical,
        "overall_score": round(overall, 3),
        "character_accuracy": round(data["character_accuracy"] / 100, 3),
        "style_consistency": round(data["style_consistency"] / 100, 3),
        "quality_score": round(data["quality"] / 100, 3),
        "composition_score": round(data["composition"] / 100, 3),
        "issues": issues,
        "should_regenerate": data.get("should_regenerate", has_critical),
        "notes": data.get("notes", ""),
        "model": MODEL,
    }


def _error_result(message):
    return {
        "passed": False,
        "overall_score": 0.0,
        "character_accuracy": 0.0,
        "style_consistency": 0.0,
        "quality_score": 0.0,
        "composition_score": 0.0,
        "issues": [{"severity": "critical", "category": "quality",
                    "description": message, "recommendation": "Fix and re-run QA."}],
        "should_regenerate": False,
        "notes": message,
        "model": MODEL,
    }
