import torch

from engine import load

torch.set_num_threads(5)
m, t = load(device="cpu")
with torch.inference_mode():
    for s in ["A red sun", "A black bicycle"]:
        x = torch.tensor([[0] + t.encode(s + " SVG:", add_special_tokens=False)])
        try:
            m(x)
        except TypeError as e:
            print("no image", e)
        zero = torch.zeros(1)
        y = m.generate(
            x,
            attention_mask=torch.ones_like(x),
            images=[(zero, zero)],
            max_new_tokens=24,
            do_sample=False,
            pad_token_id=1,
        )
        print(s, t.decode(y[0, x.shape[1] :]))
