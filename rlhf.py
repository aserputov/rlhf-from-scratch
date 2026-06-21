import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import time
import tiktoken


# ============================================================
# GPT-2 (same architecture as inference-engine)
# ============================================================

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.c_attn = nn.Linear(d_model, 3 * d_model)
        self.c_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(C, dim=2)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.tril(torch.ones(T, T, device=x.device)).unsqueeze(0).unsqueeze(0)
        scores = scores.masked_fill(mask == 0, float('-inf'))
        weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(weights, v)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(out)


class FeedForward(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.c_fc = nn.Linear(d_model, 4 * d_model)
        self.c_proj = nn.Linear(4 * d_model, d_model)

    def forward(self, x):
        x = self.c_fc(x)
        x = x * torch.sigmoid(1.702 * x)
        return self.c_proj(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = FeedForward(d_model)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT2(nn.Module):
    def __init__(self, vocab_size=50257, d_model=768, n_heads=12, n_layers=12, max_len=1024):
        super().__init__()
        self.d_model = d_model
        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)

    def forward(self, input_ids):
        B, T = input_ids.size()
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.wte(input_ids) + self.wpe(positions)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return x @ self.wte.weight.T

    def get_hidden(self, input_ids):
        B, T = input_ids.size()
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.wte(input_ids) + self.wpe(positions)
        for block in self.blocks:
            x = block(x)
        return self.ln_f(x)


def load_openai_weights(model):
    from transformers import GPT2LMHeadModel
    print("Downloading GPT-2 weights from OpenAI...")
    hf_model = GPT2LMHeadModel.from_pretrained("gpt2")
    hf_sd = hf_model.state_dict()

    model.wte.weight.data.copy_(hf_sd["transformer.wte.weight"])
    model.wpe.weight.data.copy_(hf_sd["transformer.wpe.weight"])
    model.ln_f.weight.data.copy_(hf_sd["transformer.ln_f.weight"])
    model.ln_f.bias.data.copy_(hf_sd["transformer.ln_f.bias"])

    for i, block in enumerate(model.blocks):
        prefix = f"transformer.h.{i}"
        block.ln_1.weight.data.copy_(hf_sd[f"{prefix}.ln_1.weight"])
        block.ln_1.bias.data.copy_(hf_sd[f"{prefix}.ln_1.bias"])
        block.ln_2.weight.data.copy_(hf_sd[f"{prefix}.ln_2.weight"])
        block.ln_2.bias.data.copy_(hf_sd[f"{prefix}.ln_2.bias"])
        block.attn.c_attn.weight.data.copy_(hf_sd[f"{prefix}.attn.c_attn.weight"].T)
        block.attn.c_attn.bias.data.copy_(hf_sd[f"{prefix}.attn.c_attn.bias"])
        block.attn.c_proj.weight.data.copy_(hf_sd[f"{prefix}.attn.c_proj.weight"].T)
        block.attn.c_proj.bias.data.copy_(hf_sd[f"{prefix}.attn.c_proj.bias"])
        block.mlp.c_fc.weight.data.copy_(hf_sd[f"{prefix}.mlp.c_fc.weight"].T)
        block.mlp.c_fc.bias.data.copy_(hf_sd[f"{prefix}.mlp.c_fc.bias"])
        block.mlp.c_proj.weight.data.copy_(hf_sd[f"{prefix}.mlp.c_proj.weight"].T)
        block.mlp.c_proj.bias.data.copy_(hf_sd[f"{prefix}.mlp.c_proj.bias"])

    print("Weights loaded!\n")


# ============================================================
# LoRA (same as inference-engine)
# ============================================================

class LoRALinear(nn.Module):
    def __init__(self, original_linear, rank=4, alpha=1.0, target_slices=None):
        super().__init__()
        self.original = original_linear
        self.rank = rank
        self.alpha = alpha
        in_features = original_linear.in_features
        self.target_slices = target_slices

        if target_slices is not None:
            self.lora_pairs = nn.ModuleList()
            for start, end in target_slices:
                out_dim = end - start
                A = nn.Linear(in_features, rank, bias=False)
                B = nn.Linear(rank, out_dim, bias=False)
                nn.init.kaiming_uniform_(A.weight, a=math.sqrt(5))
                nn.init.zeros_(B.weight)
                self.lora_pairs.append(nn.ModuleList([A, B]))
        else:
            out_features = original_linear.out_features
            self.A = nn.Linear(in_features, rank, bias=False)
            self.B = nn.Linear(rank, out_features, bias=False)
            nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.B.weight)

    def forward(self, x):
        base_out = self.original(x)
        if self.target_slices is not None:
            for (start, end), pair in zip(self.target_slices, self.lora_pairs):
                A, B = pair
                lora_out = B(A(x)) * self.alpha
                base_out = base_out.clone()
                base_out[:, :, start:end] = base_out[:, :, start:end] + lora_out
        else:
            lora_out = self.B(self.A(x)) * self.alpha
            base_out = base_out + lora_out
        return base_out


def apply_lora(model, rank=4, alpha=1.0):
    d_model = model.d_model
    lora_params = []

    for block in model.blocks:
        q_slice = (0, d_model)
        v_slice = (2 * d_model, 3 * d_model)
        lora_attn = LoRALinear(
            block.attn.c_attn, rank=rank, alpha=alpha,
            target_slices=[q_slice, v_slice],
        )
        block.attn.c_attn = lora_attn
        lora_params.extend(lora_attn.lora_pairs.parameters())

    for param in model.parameters():
        param.requires_grad = False
    for param in lora_params:
        param.requires_grad = True

    return lora_params


# ============================================================
# Reward Model
# ============================================================

class RewardModel(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base = base_model
        self.reward_head = nn.Linear(base_model.d_model, 1)

    def forward(self, input_ids):
        hidden = self.base.get_hidden(input_ids)
        last_hidden = hidden[:, -1, :]
        return self.reward_head(last_hidden).squeeze(-1)


def train_reward_model(reward_model, preference_pairs, epochs=3, lr=1e-4):
    reward_lora_params = apply_lora(reward_model.base, rank=4, alpha=1.0)
    all_params = list(reward_model.reward_head.parameters()) + reward_lora_params
    optimizer = torch.optim.AdamW(all_params, lr=lr)

    total_trainable = sum(p.numel() for p in all_params)
    print(f"  Reward model trainable params: {total_trainable:,}")

    for epoch in range(epochs):
        total_loss = 0
        correct = 0

        for chosen_ids, rejected_ids in preference_pairs:
            r_chosen = reward_model(chosen_ids)
            r_rejected = reward_model(rejected_ids)

            loss = -F.logsigmoid(r_chosen - r_rejected).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (r_chosen > r_rejected).float().sum().item()

        acc = correct / len(preference_pairs)
        avg_loss = total_loss / len(preference_pairs)
        print(f"  Epoch {epoch+1}/{epochs}  loss: {avg_loss:.4f}  accuracy: {acc:.1%}")

    return reward_model


# ============================================================
# PPO (Proximal Policy Optimization)
# ============================================================

def generate_response(model, prompt_ids, max_tokens=20, temperature=0.8):
    model.eval()
    tokens = list(prompt_ids)
    log_probs = []

    with torch.no_grad():
        for _ in range(max_tokens):
            input_ids = torch.tensor([tokens])
            logits = model(input_ids)
            next_logits = logits[0, -1, :] / temperature

            probs = F.softmax(next_logits, dim=-1)
            token = torch.multinomial(probs, 1).item()
            log_prob = torch.log(probs[token])

            tokens.append(token)
            log_probs.append(log_prob)

    return tokens, log_probs


def compute_log_probs(model, all_tokens, prompt_len, temperature=0.8):
    input_ids = torch.tensor([all_tokens])
    logits = model(input_ids)
    logits = logits / temperature

    log_probs = []
    for t in range(prompt_len, len(all_tokens)):
        probs = F.softmax(logits[0, t - 1, :], dim=-1)
        log_probs.append(torch.log(probs[all_tokens[t]]))

    return torch.stack(log_probs)


def ppo_step(policy_model, ref_model, reward_model, prompts, enc,
             max_tokens=20, temperature=0.8, kl_coeff=0.1, clip_eps=0.2):

    all_losses = []

    for prompt_text in prompts:
        prompt_ids = enc.encode(prompt_text)

        # 1. generate response with current policy
        full_tokens, old_log_probs_list = generate_response(
            policy_model, prompt_ids, max_tokens=max_tokens, temperature=temperature
        )
        response_tokens = full_tokens[len(prompt_ids):]

        if len(response_tokens) == 0:
            continue

        # 2. get reward
        policy_model.eval()
        with torch.no_grad():
            full_ids = torch.tensor([full_tokens])
            reward = reward_model(full_ids).item()

        # 3. compute current and ref log probs
        policy_model.train()
        current_log_probs = compute_log_probs(
            policy_model, full_tokens, len(prompt_ids), temperature
        )

        with torch.no_grad():
            ref_log_probs = compute_log_probs(
                ref_model, full_tokens, len(prompt_ids), temperature
            )

        # 4. KL penalty
        kl = (current_log_probs - ref_log_probs).mean()
        adjusted_reward = reward - kl_coeff * kl.item()

        # 5. PPO clipped objective
        old_log_probs = torch.stack(old_log_probs_list)
        ratio = torch.exp(current_log_probs - old_log_probs.detach())
        clipped_ratio = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps)
        objective = torch.min(ratio * adjusted_reward, clipped_ratio * adjusted_reward)
        loss = -objective.mean()

        all_losses.append(loss)

    if not all_losses:
        return torch.tensor(0.0)

    return torch.stack(all_losses).mean()


def train_ppo(policy_model, ref_model, reward_model, prompts, enc,
              steps=50, lr=1e-4, max_tokens=20, kl_coeff=0.1):

    lora_params = apply_lora(policy_model, rank=4, alpha=1.0)
    optimizer = torch.optim.AdamW(lora_params, lr=lr)

    total_lora = sum(p.numel() for p in lora_params)
    print(f"  Policy LoRA params: {total_lora:,}")

    for step in range(steps):
        optimizer.zero_grad()

        loss = ppo_step(
            policy_model, ref_model, reward_model, prompts, enc,
            max_tokens=max_tokens, kl_coeff=kl_coeff,
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        optimizer.step()

        if (step + 1) % 10 == 0:
            with torch.no_grad():
                sample_ids = enc.encode(prompts[0])
                full, _ = generate_response(policy_model, sample_ids, max_tokens=max_tokens)
                sample_text = enc.decode(full)

            print(f"  Step {step+1}/{steps}  loss: {loss.item():.4f}")
            print(f"    Sample: {sample_text[:100]}")


# ============================================================
# Full RLHF Pipeline
# ============================================================

def build_preference_pairs(enc):
    qa_pairs = [
        ("Q: What is 2+2? A:", " 4.", " Well, it could be 4 or maybe 5, depending on the context."),
        ("Q: What is the capital of France? A:", " Paris.", " I think it might be Paris or Lyon, not sure."),
        ("Q: Is water wet? A:", " Yes.", " That's a philosophical question with no clear answer really."),
        ("Q: What color is the sky? A:", " Blue.", " It depends on many factors and atmospheric conditions."),
        ("Q: What is 10-3? A:", " 7.", " Math is complicated, but I believe the answer might be around 7 or so."),
        ("Q: Who wrote Romeo and Juliet? A:", " Shakespeare.", " Various authors have been attributed, it's debatable."),
        ("Q: How many legs does a dog have? A:", " Four.", " Dogs typically have legs, the number can vary in some cases."),
        ("Q: What is the boiling point of water? A:", " 100 degrees Celsius.", " It depends on altitude and pressure and other factors to consider."),
    ]

    pairs = []
    for prompt, good, bad in qa_pairs:
        chosen = torch.tensor([enc.encode(prompt + good)])
        rejected = torch.tensor([enc.encode(prompt + bad)])
        pairs.append((chosen, rejected))

    return pairs


def run_rlhf_pipeline():
    enc = tiktoken.get_encoding("gpt2")

    print("=" * 60)
    print("RLHF Pipeline (from scratch)")
    print("=" * 60)

    # --- Step 1: Load base model ---
    print("\n[Step 1] Loading base GPT-2...")
    policy_model = GPT2()
    load_openai_weights(policy_model)

    ref_model = GPT2()
    load_openai_weights(ref_model)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    # --- Show base model behavior ---
    prompts = ["Q: What is 2+2? A:", "Q: What is the capital of France? A:"]
    print("\n  Base model outputs (before RLHF):")
    with torch.no_grad():
        for p in prompts:
            ids = enc.encode(p)
            full, _ = generate_response(policy_model, ids, max_tokens=20, temperature=0.3)
            print(f"    {enc.decode(full)[:80]}")

    # --- Step 2: Train reward model ---
    print("\n[Step 2] Training reward model...")
    reward_base = GPT2()
    load_openai_weights(reward_base)
    reward_model = RewardModel(reward_base)

    pairs = build_preference_pairs(enc)
    start = time.time()
    train_reward_model(reward_model, pairs, epochs=20, lr=3e-4)
    print(f"  Reward model trained in {time.time() - start:.1f}s")

    # --- Verify reward model ---
    print("\n  Reward model verification:")
    reward_model.eval()
    with torch.no_grad():
        test_good = torch.tensor([enc.encode("Q: What is 2+2? A: 4.")])
        test_bad = torch.tensor([enc.encode("Q: What is 2+2? A: Well, it could be 4 or maybe 5, depending on the context.")])
        r_good = reward_model(test_good).item()
        r_bad = reward_model(test_bad).item()
        print(f"    Concise answer score: {r_good:.3f}")
        print(f"    Verbose answer score: {r_bad:.3f}")
        print(f"    Prefers concise: {r_good > r_bad}")

    # --- Step 3: PPO ---
    print("\n[Step 3] PPO training...")
    train_prompts = [
        "Q: What is 2+2? A:",
        "Q: What is the capital of France? A:",
        "Q: Is water wet? A:",
        "Q: What color is the sky? A:",
    ]

    start = time.time()
    train_ppo(
        policy_model, ref_model, reward_model, train_prompts, enc,
        steps=50, lr=1e-4, max_tokens=15, kl_coeff=0.05,
    )
    print(f"  PPO trained in {time.time() - start:.1f}s")

    # --- Final comparison ---
    print("\n" + "=" * 60)
    print("Results: Before vs After RLHF")
    print("=" * 60)

    test_prompts = [
        "Q: What is 2+2? A:",
        "Q: What is the capital of France? A:",
        "Q: What is 10-3? A:",
        "Q: Who wrote Romeo and Juliet? A:",
    ]

    print("\n  After RLHF:")
    policy_model.eval()
    with torch.no_grad():
        for p in test_prompts:
            ids = enc.encode(p)
            full, _ = generate_response(policy_model, ids, max_tokens=15, temperature=0.3)
            text = enc.decode(full)
            reward = reward_model(torch.tensor([full])).item()
            print(f"    {text[:80]}  [reward: {reward:.2f}]")

    print("\n  Reference (no RLHF):")
    with torch.no_grad():
        for p in test_prompts:
            ids = enc.encode(p)
            full, _ = generate_response(ref_model, ids, max_tokens=15, temperature=0.3)
            text = enc.decode(full)
            reward = reward_model(torch.tensor([full])).item()
            print(f"    {text[:80]}  [reward: {reward:.2f}]")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    run_rlhf_pipeline()
