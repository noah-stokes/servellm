import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from servellm import Engine


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    torch.manual_seed(7)
    torch.set_num_threads(1)
    config = LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=48,
                         num_attention_heads=4, num_key_value_heads=2,
                         num_hidden_layers=2, max_position_embeddings=64, eos_token_id=None)
    reference = LlamaForCausalLM(config).eval()
    path = tmp_path_factory.mktemp("model")
    reference.save_pretrained(path)
    return path, reference


def test_decoder(checkpoint):
    path, reference = checkpoint
    engine = Engine(path, page_size=2, num_pages=16)
    ids = [1, 8, 3, 5]
    with torch.no_grad():
        expected = reference(torch.tensor([ids])).logits[0]
    pages = [[4, 2]] * 4
    actual = engine.model.batch(ids[:3], [0, 1, 2], pages[:3])
    torch.testing.assert_close(actual, expected[:3], atol=2e-6, rtol=1e-5)
    last = engine.model.batch(ids[-1:], [3], pages[-1:])
    torch.testing.assert_close(last[0], expected[-1], atol=2e-6, rtol=1e-5)
    assert engine.generate(ids, 1) == [expected[-1].argmax().item()]


def test_continuous_batch(checkpoint):
    path, _ = checkpoint
    engine = Engine(path, page_size=2, num_pages=6, step_tokens=3)
    prompts = [[2, 3, 7, 1], [3], [9, 11]]
    expected = [engine.generate(p, 4) for p in prompts]
    ids = [engine.submit(prompts[0], 4)]
    assert not engine.step()
    ids.extend(engine.submit(p, 4) for p in prompts[1:])
    outputs = {key: [] for key in ids}
    while engine.active or engine.waiting:
        for event in engine.step():
            outputs[event.request_id].append(event.token_id)
    assert list(outputs.values()) == expected
    key = engine.submit(prompts[0], 4)
    engine.step()
    engine.cancel(key)
    assert len(set(engine.free)) == 6 and engine.reserved == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fused", [False, True])
def test_cuda(checkpoint, fused):
    path, reference = checkpoint
    engine = Engine(path, device="cuda", fused=fused, page_size=2)
    ids = [1, 3, 5]
    actual = engine.model.batch(ids, [0, 1, 2], [[2, 0]] * 3)
    expected = reference(torch.tensor([ids])).logits[0].detach()
    torch.testing.assert_close(actual.float().cpu(), expected, atol=0.006, rtol=0.03)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_graph_page_reuse(checkpoint):
    path, _ = checkpoint
    eager = Engine(path, device="cuda", page_size=2)
    graph = Engine(path, device="cuda", page_size=2, graph_sizes=[1])
    for prompt in ([1, 2], [5, 7, 3]):
        assert graph.generate(prompt, 5) == eager.generate(prompt, 5)
    assert 1 in graph.model.graphs.entries


def test_speculation(checkpoint):
    from servellm.speculative import speculate
    path, _ = checkpoint
    engine = Engine(path, page_size=2)
    draft = Engine(path, page_size=2).model
    prompt = [1, 7, 9]
    expected = engine.generate(prompt, 12)
    tokens, (accepted, proposed) = speculate(engine.model, draft, prompt, 12, 3)
    assert tokens == expected and accepted == proposed > 0
    draft.weights["lm_head.weight"].zero_()
    tokens, (accepted, proposed) = speculate(engine.model, draft, prompt, 12, 3)
    assert tokens == expected and accepted < proposed


def test_masked_attention_baseline(checkpoint):
    from servellm.cuda import reference_attention
    path, _ = checkpoint
    engine = Engine(path, page_size=2, step_tokens=3)
    requests = [([1, 2, 3], 7), ([4], 5)]
    expected = [engine.generate(prompt, budget) for prompt, budget in requests]
    engine.model.attention = reference_attention
    keys = [engine.submit(prompt, budget) for prompt, budget in requests]
    actual = {key: [] for key in keys}
    while engine.active or engine.waiting:
        for token in engine.step():
            actual[token.request_id].append(token.token_id)
    assert list(actual.values()) == expected


def test_speculation_partial_and_eos(checkpoint):
    from servellm.speculative import speculate
    path, _ = checkpoint
    target = Engine(path, page_size=2)
    draft = Engine(path, page_size=2).model
    prompt = [1, 7]
    expected = target.generate(prompt, 9)
    original = draft.batch

    def reject_second(tokens, positions, tables):
        logits = original(tokens, positions, tables).clone()
        if positions[-1] == len(prompt):
            logits[-1] = logits[-1].roll(1)
        return logits

    draft.batch = reject_second
    tokens, (accepted, proposed) = speculate(target.model, draft, prompt, 9, 4)
    assert tokens == expected and 0 < accepted < proposed
    target.model.config["eos_token_id"] = expected[1]
    tokens, _ = speculate(target.model, draft, prompt, 9, 4)
    assert tokens == expected[:expected.index(expected[1]) + 1]


def test_queued_cancellation(checkpoint):
    path, _ = checkpoint
    engine = Engine(path, num_pages=1)
    first = engine.submit([1], 5)
    second = engine.submit([2], 2)
    engine.step()
    engine.cancel(second)
    engine.cancel(first)
    assert engine.step() == [] and engine.reserved == 0
