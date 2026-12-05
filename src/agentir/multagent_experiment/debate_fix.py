"""Debate + fix (post-hoc, reported as its own arm): Leo's Debate v10 with three changes to question vetting.

Diagnosed on the first 30 live targets (151-180, 3B user, 10 rounds), where 19% of rounds asked no question:
  1. "unsupported" (no candidate caption mentions the detail) no longer rejects a question. A detail the
     captions leave open is unknown, which is what Debate's own RULES say. Questions that refer to
     retrieval candidates ("which photo ...") are still rejected.
  2. Only questions actually asked are blocked for later rounds. Before, any question rejected once stayed
     blocked for the whole dialogue, and the specialists usually converge on the coordinator's question,
     so the specialist fallback had nothing left.
  3. Last resort: if nothing passes, ask the first proposal (coordinator first, then specialists) that is
     not already asked, not already known and not about the candidates.
Everything else (prompts, roles, two discussion rounds, coordinator revision, filter calls, answering,
PlugIR's rewrite, ranking) is unchanged from debate.py.
"""
import re

from .debate import (CANDIDATE_QUESTION, DISCUSSION_ROUNDS, MAX_CALLS_PER_ROUND, DebateChat, ROLES,
                     coordinator_revision_instruction, filter_debate_proposals, precheck_debate_proposal,
                     prompt_rejection_feedback, question_key, valid_question)
from .multi_agent import generate_agent_dialogue

DEBATE_FIX_POLICY = "specialists_target_questions_v10_fix1"
HARD_REJECT = ("already_asked", "already_known", "previously_rejected", "invalid_output", "abstain", "duplicate")


def refers_to_candidates(question):
    return bool(CANDIDATE_QUESTION.search(re.sub(r"[\W_]+", " ", question or "")))


def acceptable(gate, question):
    """Fix 1: 'unknown' as before, and 'unsupported' unless the question is about the retrieval candidates."""
    status = gate["status"]
    return status == "unknown" or (status == "unsupported" and valid_question(question)
                                   and not refers_to_candidates(question))


def debate_round_fix(chat, context, record, neutral, interaction, *, critique=False, prior_attempts=()):
    shared = context.candidates(neutral, interaction, "shared", record)
    common = {"record": record, "query": neutral, "candidates": shared["captions"],
              "attempted_proposals": prompt_rejection_feedback(prior_attempts, record)}
    transcript = []
    for role in ROLES:
        transcript.append({"stage": "opening", "discussion_round": 0, "role": role,
                           "content": chat.complete("opening", role, common)})
    discussion = []
    for discussion_round in range(1, DISCUSSION_ROUNDS + 1):
        snapshot = list(transcript)
        responses = [{"stage": "discussion", "discussion_round": discussion_round, "role": role,
                      "content": chat.complete("discussion", role, {**common, "discussion_round": discussion_round,
                                                                    "transcript": snapshot})} for role in ROLES]
        transcript.extend(responses)
        discussion.append({"round": discussion_round, "messages": responses})

    # Fix 2: block only questions actually asked in this dialogue.
    blocked = {question_key(qa["question"]) for qa in record["dialogue"]}
    coordinator_attempts, attempts, omitted_slots = [], [], []
    selected, selected_by = None, None
    for attempt in range(2):
        payload = {**common, "transcript": list(transcript)}
        if attempt:
            previous = coordinator_attempts[-1]
            payload["revision_feedback"] = {"previous_proposal": previous["proposal"], "rejection": previous["validation"],
                "instruction": coordinator_revision_instruction(previous["proposal"], previous["validation"], shared["captions"])}
        result = chat.complete("coordinate", "coordinator", payload)
        proposal = {"question": result["question"], "evidence_ids": result["evidence_ids"], "owner": "coordinator", "slot": 0}
        malformed = result.get("format_recovery") == "abstained"
        gate = ({"status": "invalid_output", "reason": result["reason"]} if malformed
                else precheck_debate_proposal(record, proposal, shared["captions"], blocked))
        if gate is None:
            decisions, omitted = filter_debate_proposals(chat, record, shared["captions"], [proposal])
            gate = decisions[0]
            omitted_slots.extend(omitted)
        accepted = acceptable(gate, proposal["question"])
        coordinator_attempts.append({"attempt": attempt, "proposal": proposal, "reason": result["reason"],
            "unresolved_disagreement": result["unresolved_disagreement"], "validation": gate, "accepted": accepted})
        attempts.append({"owner": "coordinator", "slot": 0, "attempt": attempt, "proposal": proposal, "filter": gate})
        if accepted:
            selected, selected_by = proposal, "coordinator"
            break
        if malformed:
            break

    fallback_attempts = []
    if selected is None:  # Specialist fallback, same acceptance rule as fix 1.
        seen, pending = set(), []
        for slot, message in enumerate(discussion[-1]["messages"]):
            content = message["content"]
            proposal = {"question": content["question"], "evidence_ids": content["evidence_ids"],
                        "owner": message["role"], "slot": slot}
            gate = precheck_debate_proposal(record, proposal, shared["captions"], blocked)
            key = question_key(proposal["question"])
            if gate is None:
                if key in seen:
                    gate = {"status": "duplicate", "reason": "Same fallback question already under review."}
                else:
                    pending.append(proposal)
                    seen.add(key)
            fallback_attempts.append({"owner": message["role"], "slot": slot, "attempt": 0, "proposal": proposal, "filter": gate})
        decisions, omitted = filter_debate_proposals(chat, record, shared["captions"], pending, fallback=True)
        omitted_slots.extend(omitted)
        for item in fallback_attempts:
            if item["filter"] is None:
                item["filter"] = decisions.get(item["slot"], {"status": "ambiguous", "reason": "Not judged."})
        attempts.extend(fallback_attempts)
        hit = next((item for item in fallback_attempts if acceptable(item["filter"], item["proposal"]["question"])), None)
        if hit is not None:
            selected, selected_by = hit["proposal"], "specialist_fallback"

    if selected is None:  # Fix 3: last resort, first proposal that is not a hard rejection.
        hit = next((item for item in attempts if valid_question(item["proposal"]["question"])
                    and item["filter"]["status"] not in HARD_REJECT
                    and question_key(item["proposal"]["question"]) not in blocked
                    and not refers_to_candidates(item["proposal"]["question"])), None)
        if hit is not None:
            selected, selected_by = hit["proposal"], "last_resort"

    final = [selected] if selected is not None else []
    memory = [{"question": item["proposal"]["question"], "owner": item["owner"], "status": item["filter"]["status"],
               "reason": item["filter"]["reason"],
               "blocked": item["proposal"] is selected or item["filter"]["status"] in ("already_asked", "already_known"),
               "selected": item["proposal"] is selected} for item in attempts if valid_question(item["proposal"]["question"])]
    return {"selector": "debate_fix", "shared_retrieval": shared, "role_preferences": dict(ROLES),
            "transcript": transcript, "discussion_rounds": discussion, "coordinator_attempts": coordinator_attempts,
            "coordinator_revision_used": len(coordinator_attempts) == 2, "fallback_attempts": fallback_attempts,
            "question_source": selected["owner"] if selected is not None else None, "selected_by": selected_by,
            "attempts": attempts, "before_critique": final, "final_proposals": final, "question_memory": memory,
            "filter_omitted_slots": omitted_slots, "critique_decision": None, "critique_attempts": [],
            "skip_reason": None if selected is not None else "no_valid_debate_question",
            "selected_question": selected["question"] if selected is not None else None, "kl": []}


def generate_debate_fix_dialogue(*args, settings, **kwargs):
    if settings.max_calls_per_round < MAX_CALLS_PER_ROUND:
        raise ValueError("Debate needs a call ceiling of at least 14.")
    return generate_agent_dialogue(*args, settings=settings, critique=False, round_builder=debate_round_fix,
                                   chat_class=DebateChat, method_policy=DEBATE_FIX_POLICY, **kwargs)
