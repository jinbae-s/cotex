# Copyright 2026 Accio Team, Alibaba Group
# Modified for cotex: adapted Metis rollouts to the local training gateway.
# See LICENSE in the repository root for upstream terms.

"""Native Metis tool transport and answer extraction."""

import base64, json, re, uuid
from io import BytesIO
import requests
from PIL import Image

ACTION_STOP_TOKEN = "</tool_call>"


def encode_image_to_data_uri(path: str) -> str:
    img = Image.open(path).convert("RGB")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def extract_answer(text: str) -> str:
    """Same extraction rule as verl_tool/workers/reward_manager/metis.py's extract_answer()."""
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return match.group(1).strip() if match else text


def call_tool_server(
    url: str, traj_id: str, action_text: str, is_last_step: bool, original_images_b64
):
    payload = {
        "trajectory_ids": [traj_id],
        "actions": [action_text],
        "finish": [False],
        "is_last_step": [is_last_step],
        "extra_fields": [{"images": original_images_b64} if original_images_b64 else {}],
    }
    resp = requests.post(url, json=payload, timeout=400)
    resp.raise_for_status()
    data = resp.json()
    return data["observations"][0], bool(data["dones"][0]), bool(data["valids"][0])


def finish_tool_trajectory(url: str, traj_id: str):
    try:
        requests.post(
            url,
            json={
                "trajectory_ids": [traj_id],
                "actions": [""],
                "finish": [True],
                "is_last_step": [True],
            },
            timeout=30,
        )
    except requests.RequestException:
        pass


def chat_completion(client, model, messages, max_tokens, temperature):
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        stop=[ACTION_STOP_TOKEN, "<|im_end|>"],
        extra_body={"include_stop_str_in_output": True},
    )
    content = response.choices[0].message.content or ""
    completion_tokens = response.usage.completion_tokens if response.usage else 0
    if "<tool_call>" in content and ACTION_STOP_TOKEN not in content:
        content += ACTION_STOP_TOKEN
    return content, completion_tokens


def parse_tool_call(text):
    matches = re.findall(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL)
    if not matches:
        return None, {}
    try:
        call = json.loads(matches[-1].strip())
    except (json.JSONDecodeError, TypeError):
        return None, {}
    if not isinstance(call, dict):
        return None, {}
    arguments = call.get("arguments", {})
    return call.get("name"), arguments if isinstance(arguments, dict) else {}


def system_content(row):
    paths = row["system_images"]
    parts = row["system"].split("<image>")
    assert len(paths) == len(parts) - 1 == row["ICL"]
    if not paths:
        return parts[0]
    content = []
    for index, part in enumerate(parts):
        if part:
            content.append({"type": "text", "text": part})
        if index < len(paths):
            content.append(
                {"type": "image_url", "image_url": {"url": encode_image_to_data_uri(paths[index])}}
            )
    return content


def run_inference_single(
    client,
    model_name,
    image_path,
    question_text,
    tool_server_url,
    max_turns,
    max_new_tokens_per_turn,
    max_response_tokens,
    temperature,
    system_prompt=None,
):
    paths = [image_path] if isinstance(image_path, str) else image_path
    available_images = [encode_image_to_data_uri(path) for path in paths]
    if not system_prompt:
        raise ValueError("Missing Metis system prompt")
    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": [
                *[{"type": "image_url", "image_url": {"url": uri}} for uri in available_images],
                {"type": "text", "text": question_text},
            ],
        },
    ]

    traj_id = uuid.uuid4().hex
    turn_history = []
    full_response = ""
    status = "success"
    turns = 0
    try:
        for turn in range(max_turns + 1):
            is_last_step = turn == max_turns
            remaining_budget = max(
                max_response_tokens - sum(t.get("completion_tokens", 0) for t in turn_history), 0
            )
            max_tokens = min(max_new_tokens_per_turn, remaining_budget)
            if max_tokens <= 0:
                status = "max_turns_exceeded"
                break

            gen_text, completion_tokens = chat_completion(
                client, model_name, messages, max_tokens, temperature
            )
            full_response += gen_text
            turns = turn + 1

            turn_data = {
                "turn": turn,
                "output": gen_text,
                "completion_tokens": completion_tokens,
                "action_type": None,
            }

            if ACTION_STOP_TOKEN in gen_text:
                action_text = gen_text.split(ACTION_STOP_TOKEN)[0] + ACTION_STOP_TOKEN
                if is_last_step:
                    turn_data["action_type"] = "tool_call_truncated"
                    turn_history.append(turn_data)
                    status = "max_turns_exceeded"
                    break

                turn_data["action_type"] = "tool_call"
                obs, done, valid = call_tool_server(
                    tool_server_url, traj_id, action_text, is_last_step, available_images
                )
                obs_text = obs if isinstance(obs, str) else obs.get("obs", "")
                obs_images = [] if isinstance(obs, str) else (obs.get("image") or [])
                if isinstance(obs_images, str):
                    obs_images = [obs_images]
                available_images.extend(obs_images)
                turn_data["observation_text"] = obs_text
                turn_data["available_image_count"] = len(available_images)
                turn_data["valid_action"] = valid
                turn_history.append(turn_data)

                messages.append({"role": "assistant", "content": action_text})
                user_content = [{"type": "text", "text": obs_text}]
                for img_uri in obs_images:
                    user_content.append({"type": "image_url", "image_url": {"url": img_uri}})
                messages.append({"role": "user", "content": user_content})

                if done:
                    break
            else:
                turn_data["action_type"] = "answer" if "<answer>" in gen_text else "no_answer"
                turn_history.append(turn_data)
                if "<answer>" not in gen_text:
                    status = "no_answer"
                break
    except Exception as e:
        import traceback

        traceback.print_exc()
        return {
            "status": "error",
            "full_response": full_response,
            "error": str(e),
            "turns": turns,
            "turn_history": turn_history,
        }
    finally:
        finish_tool_trajectory(tool_server_url, traj_id)

    if "<answer>" not in full_response and status == "success":
        status = "max_turns_exceeded" if turns >= max_turns + 1 else "no_answer"

    return {
        "status": status,
        "full_response": full_response,
        "turns": turns,
        "turn_history": turn_history,
    }
