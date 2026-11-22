from transformers import AutoTokenizer


def check_tokenizers(target, draft):
    left, right = (AutoTokenizer.from_pretrained(path) for path in (target, draft))
    if left.get_vocab() != right.get_vocab() or left.all_special_ids != right.all_special_ids:
        raise ValueError("draft and target token mappings must match")


def block(model, tokens, start, pages):
    positions = list(range(start, start + len(tokens)))
    return model.batch(tokens, positions, [pages] * len(tokens))


def speculate(target, draft, prompt, budget, window):
    prefix = list(prompt)
    pages = list(range((len(prompt) + budget - 2) // target.page_size + 1))
    target_cursor = draft_cursor = 0
    stop = target.config.get("eos_token_id")
    proposed_count = accepted_count = 0
    while len(prefix) < len(prompt) + budget:
        remaining = len(prompt) + budget - len(prefix)
        trial = prefix.copy()
        count = min(window, remaining - 1)
        for _ in range(count if target.parallel.rank == 0 else 0):
            logits = block(draft, trial[draft_cursor:], draft_cursor, pages)
            draft_cursor = len(trial)
            trial.append(logits[-1].argmax().item())
            if trial[-1] == stop:
                break
        proposals = target.parallel.share_proposals(trial[len(prefix):], count, target.device)
        trial = prefix + proposals
        proposed_count += len(proposals)
        logits = block(target, trial[target_cursor:], target_cursor, pages)
        verified = logits[len(prefix) - 1 - target_cursor:].argmax(-1).tolist()
        for i, token in enumerate(verified):
            prefix.append(token)
            matched = i < len(proposals) and token == proposals[i]
            accepted_count += int(matched)
            if token == stop:
                return prefix[len(prompt):], (accepted_count, proposed_count)
            if not matched:
                break
        # The next write replaces any rejected suffix in both caches.
        target_cursor = len(prefix) - 1
        draft_cursor = min(draft_cursor, target_cursor)
    return prefix[len(prompt):], (accepted_count, proposed_count)
