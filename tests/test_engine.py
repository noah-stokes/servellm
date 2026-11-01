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
