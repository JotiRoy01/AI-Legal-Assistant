from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

import torch


class DraftGenerator:

    def __init__(
        self,
        model_name: str = "google/flan-t5-base"
    ):

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name
        ).to(self.device)

    def build_prompt(
        self,
        query: str,
        evidence_chunks
    ) -> str:

        evidence_text = "\n\n".join([
            f"[Evidence {i+1}]\n{chunk['chunk'].text}"
            for i, chunk in enumerate(evidence_chunks)
        ])

        prompt = f"""
You are a legal document assistant.

STRICT RULES:
- ONLY use the provided evidence
- DO NOT hallucinate
- DO NOT invent facts
- If evidence is insufficient, say so

TASK:
{query}

EVIDENCE:
{evidence_text}

Generate:
1. Grounded summary
2. Key findings
3. Supporting evidence
4. Risk notes
"""

        return prompt

    def generate(
        self,
        query: str,
        evidence_chunks,
        max_new_tokens: int = 256
    ) -> str:

        prompt = self.build_prompt(
            query,
            evidence_chunks
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024
        ).to(self.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.1,
            do_sample=False
        )

        generated_text = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        return generated_text