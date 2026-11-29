"""Live conversation variants: is the conversation holding the caption mix back?

Runs live_experiment.py on the same targets with one thing changed, so each variant can be
compared with the first pilot and with each other:
    blip2     the answerer is BLIP-2 FlanT5-XL with PlugIR's prompt and greedy decoding
    visible   the question writer may only ask about things a photo can show; answers of
              "unknown" stay out of the rewrite
    both      the two changes together

Usage: python live_variants.py blip2 [number of targets]
BLIP-2 needs about 16 GB of disk and 8 GB of memory.
"""
import sys

from PIL import Image
import torch

import live_experiment as live


VARIANTS = ("blip2", "visible", "both")
BLIP2_ID = "Salesforce/blip2-flan-t5-xl"
BLIP2_DEVICE = "mps"
VISIBLE_RULE = (
    " Ask only about things a photo can show: objects, people, clothing, colors, materials, actions, "
    "positions, how many, the place and the background. Never ask about age, height, names, thoughts, "
    "feelings, favorites or anything else a photo cannot show. Prefer what, which and how many over "
    "yes-or-no questions."
)
UNKNOWN = "unknown"


def use_blip2():
    """Replace the answerer with PlugIR's: the current query, the question, greedy decoding."""
    from transformers import Blip2ForConditionalGeneration, Blip2Processor
    processor = Blip2Processor.from_pretrained(BLIP2_ID)
    model = Blip2ForConditionalGeneration.from_pretrained(BLIP2_ID, torch_dtype=torch.float16).to(BLIP2_DEVICE).eval()

    def answer(photo, query, question, seed):
        prompt = f"Question: {query}. {question} Answer:"
        inputs = processor(images=Image.open(photo).convert("RGB"), text=prompt, return_tensors="pt").to(BLIP2_DEVICE, torch.float16)
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False)
        return processor.decode(output[0], skip_special_tokens=True).strip() or UNKNOWN

    return answer


def use_visible_questions(blip2_answer=None):
    """Restrict questions; let the Qwen answerer say unknown; keep unknowns out of the rewrite."""
    live.QUESTION_SYSTEM += VISIBLE_RULE
    if blip2_answer is None:
        original_chat = live.chat

        def chat(model, messages, temperature, seed, max_tokens, field=None):
            if model == live.VISION_MODEL:
                prompt = messages[0]["content"].replace(
                    "Answer in a few words.", f"Answer in a few words. If the photo does not show it, answer: {UNKNOWN}.")
                messages = [{**messages[0], "content": prompt}]
            return original_chat(model, messages, temperature, seed, max_tokens, field)

        live.chat = chat
    original_rewrite = live.rewrite

    def rewrite(caption, turns, previous, seed):
        known = [(q, a) for q, a in turns if UNKNOWN not in a.casefold()]
        return original_rewrite(caption, known, previous, seed) if known else previous

    live.rewrite = rewrite


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in VARIANTS:
        raise SystemExit(f"Usage: python live_variants.py {{{'|'.join(VARIANTS)}}} [targets]")
    variant = sys.argv[1]
    if len(sys.argv) > 2:
        live.N_TARGETS = int(sys.argv[2])
    blip2_answer = use_blip2() if variant in ("blip2", "both") else None
    if variant in ("visible", "both"):
        use_visible_questions(blip2_answer)
    if blip2_answer:
        # converse() passes the photo and question; PlugIR's prompt also needs the current query.
        original_select = live.select_question
        state = {}

        def select_question(retriever, query, questions, round_number):
            state["query"] = query
            return original_select(retriever, query, questions, round_number)

        live.select_question = select_question
        live.answer = lambda photo, question, seed: blip2_answer(photo, state["query"], question, seed)
    live.STORE = f"data/live/variant_{variant}.json"
    live.IMAGE_DIR = "data/live/photos"
    live.main()


if __name__ == "__main__":
    main()
