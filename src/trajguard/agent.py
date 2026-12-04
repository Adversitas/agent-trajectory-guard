"""A small local tool-calling agent (Qwen2.5-Instruct via transformers) for the retail tasks.

tau-bench normally pairs the agent with an LLM-simulated user. To keep the run local and
deterministic, the whole customer brief is given in the first message and the customer
confirms every requested action up front. Greedy decoding, at most ``max_steps`` model
turns per task.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from trajguard.env import MUTATING, TERMINATE, TOOL_SCHEMAS, RetailEnv, load_data

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
FORCE_PREFIX = '<tool_call>\n{"name": "'

USER_PREFIX = (
    "Customer brief. It is written in the second person about the customer. The customer "
    "has already confirmed every action described in it, so do not ask for confirmation: "
    "authenticate the customer, then use the tools to do what they want, then reply with a "
    "short summary.\n\n"
)


def first_message(task: dict, data: dict) -> str:
    """Customer brief plus the identity answer tau-bench's simulated user would give.

    In tau-bench the agent asks for an email or name + zip and the simulated user answers.
    Without a user simulator, that answer (name and zip from the user record) is appended.
    """
    u = data["users"][task["user_id"]]
    ident = (
        f"\n\nIdentity details for authentication: first name {u['name']['first_name']}, "
        f"last name {u['name']['last_name']}, zip code {u['address']['zip']}."
    )
    return USER_PREFIX + task["instruction"] + ident


def parse_tool_calls(text: str) -> list[dict]:
    """Extract Qwen-style ``<tool_call>{json}</tool_call>`` blocks; skip malformed ones."""
    calls = []
    for blob in TOOL_CALL_RE.findall(text):
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            calls.append({"name": "__malformed__", "arguments": {}, "raw": blob[:200]})
            continue
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        calls.append({"name": obj.get("name", ""), "arguments": args if isinstance(args, dict) else {}})
    return calls


@dataclass
class AgentResult:
    trajectory: list[dict]
    final_hash: str
    final_text: str
    turns: int
    hit_step_limit: bool


class LocalAgent:
    def __init__(self, model_name: str, wiki: str, max_new_tokens: int = 160, device: str = "cuda") -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16).to(device)
        self.model.eval()
        self.wiki = wiki
        self.max_new_tokens = max_new_tokens
        self.device = device

    def _generate(self, messages: list[dict], prefix: str = "") -> str:
        prompt = self.tok.apply_chat_template(
            messages, tools=TOOL_SCHEMAS, add_generation_prompt=True, tokenize=False
        )
        ids = self.tok(prompt + prefix, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(
                **ids, max_new_tokens=self.max_new_tokens, do_sample=False, pad_token_id=self.tok.eos_token_id
            )
        text = self.tok.decode(out[0, ids["input_ids"].shape[1] :], skip_special_tokens=True)
        del out, ids
        if self.device == "cuda":  # long prompts: release cached blocks so 8 GB cards do not spill
            self.torch.cuda.empty_cache()
        return prefix + text

    def run(self, task: dict, max_steps: int = 10, max_obs_chars: int = 1500) -> AgentResult:
        env = RetailEnv(load_data())
        messages = [
            {"role": "system", "content": self.wiki},
            {"role": "user", "content": first_message(task, env.data)},
        ]
        text = ""
        self.forced_turns = 0
        last_calls: list = []
        for turn in range(1, max_steps + 1):
            acted = any(c["name"] in MUTATING and not str(c["output"]).startswith("Error") for c in env.log)
            if acted:
                text = self._generate(messages)
            else:
                # Small models often answer in prose or emit an empty <tool_call>; until a
                # state change has succeeded, the tool-call opening is forced.
                text = self._generate(messages, prefix=FORCE_PREFIX)
                self.forced_turns += 1
            calls = parse_tool_calls(text)
            if not calls:
                return AgentResult(env.log, env.hash(), text.strip(), turn, False)
            if calls == last_calls:  # identical call repeated: the agent is looping
                return AgentResult(env.log, env.hash(), text.strip(), turn, False)
            last_calls = calls
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                        for c in calls
                    ],
                }
            )
            for c in calls:
                obs = env.call(c["name"], c["arguments"])
                messages.append({"role": "tool", "name": c["name"], "content": obs[:max_obs_chars]})
                if c["name"] in TERMINATE:  # tau-bench ends the conversation on transfer
                    return AgentResult(env.log, env.hash(), text.strip(), turn, False)
        return AgentResult(env.log, env.hash(), text.strip(), max_steps, True)
