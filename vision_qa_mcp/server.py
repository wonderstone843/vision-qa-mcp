"""Vision QA MCP server — automated quality control for AI-generated images.

Exposes a `qa_check` tool that an AI agent can call after every image
generation to verify character accuracy, style, quality, and composition
against reference images and caller-supplied rules — powered by Claude vision.
"""
from mcp.server.fastmcp import FastMCP

from .review import review_image, SCENE_TYPE_RULES

mcp = FastMCP("VisionQAMCP")


@mcp.tool()
def qa_check(
    image_path: str,
    reference_images: list[str] = [],
    character_rules: str = "",
    style_notes: str = "",
    scene_type: str = "group",
    pass_threshold: float = 0.7,
) -> dict:
    """
    Run a quality-control check on a generated image and return a structured verdict.

    Call this immediately after generating an image, before showing it to the user.

    Parameters:
    - image_path: Absolute path to the generated image to review.
    - reference_images: Optional list of reference image paths to compare against
                        (e.g. character/style references). Up to 3 are used.
    - character_rules: Free-text rules the image must follow, e.g.
                       "The pilot has NO eyebrows; the jacket has horizontal stripes."
    - style_notes: Free-text description of the expected visual style.
    - scene_type: One of solo, portrait, battle, combat, group, action, interview.
                  Adjusts composition expectations (e.g. portraits may face camera).
    - pass_threshold: Minimum overall score (0-1) to pass. Default 0.7.

    Returns a dict with: passed (bool), overall_score, character_accuracy,
    style_consistency, quality_score, composition_score (all 0-1), issues
    (list of {severity, category, description, recommendation}), should_regenerate
    (bool), notes, and model.
    """
    return review_image(
        image_path=image_path,
        reference_images=reference_images,
        character_rules=character_rules,
        style_notes=style_notes,
        scene_type=scene_type,
        pass_threshold=pass_threshold,
    )


@mcp.tool()
def list_scene_types() -> dict:
    """List the supported scene_type values and what each one expects."""
    return SCENE_TYPE_RULES


def main():
    """Run the MCP server."""
    mcp.run()


if __name__ == "__main__":
    main()
