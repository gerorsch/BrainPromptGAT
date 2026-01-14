"""
Legacy helper for ROI textual prompts.

In earlier iterations this script generated LLM-based embeddings for each AAL ROI and
saved them as `roi_bert_embeddings.pt` to be injected into the GAT model as prompts.

After aligning `BrainPromptGAT` with the correct BrainPrompt paper (1562), all textual
prompts were removed from the GNN baseline. This script is kept only as documentation
of that previous experiment and is no longer used by the training code.
"""


def main():
    """
    Minimal entry point kept to avoid breaking old commands.
    It simply informs the user that ROI textual prompts are deprecated.
    """
    print(
        "[BrainPromptGAT] generate_prompts.py is deprecated.\n"
        "Textual ROI prompts are no longer used in the current GAT baseline.\n"
        "You can safely ignore this script for all standard experiments."
    )


if __name__ == "__main__":
    main()
