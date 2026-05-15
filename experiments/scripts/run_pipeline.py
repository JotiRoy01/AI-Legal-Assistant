from ai_legal_assistant.pipeline import (
    LegalAssistantPipeline
)
#data/raw/my_hand_writting_note.pdf

def main():

    pipeline = LegalAssistantPipeline()

    try:
        result = pipeline.run(
            pdf_path="data/raw/AI Engineer - Assessment.pdf",
            query="Generate a legal case summary"
        )
    except Exception as exc:
        print("\nERROR: Pipeline execution failed:\n")
        print(str(exc))
        return

    print("\\n")
    print("=" * 80)
    print("GENERATED DRAFT")
    print("=" * 80)
    print("\\n")

    print(result["draft"])

    print("\\n")
    print("=" * 80)
    print("RETRIEVED EVIDENCE")
    print("=" * 80)
    print("\\n")

    for idx, item in enumerate(result["evidence"]):

        print(f"Evidence {idx+1}")
        print("-" * 40)

        print(
            item["chunk"].text[:500]
        )

        print("\\n")


if __name__ == "__main__":
    main()