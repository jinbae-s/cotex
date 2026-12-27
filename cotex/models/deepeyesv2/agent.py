# Modified for cotex: extracted DeepEyesV2 tool observations for training.
# See LICENSE in the repository root for upstream terms.

"""Build native DeepEyesV2 training observations from Python tool outputs."""

from .prompt import AGENT_CONFIG
from .agent_utils import check_white_image, encode_pil_image_to_base64, maybe_resize_image_v2


def prepare_inputs_agent_turn(self, agent_response, execute_outputs):
    return_image_list = execute_outputs.get("images", [])

    return_content = AGENT_CONFIG["return_template"].format(
        stdout=execute_outputs["stdout"], stderr=execute_outputs["stderr"]
    )

    return_msgs = [
        {
            "role": "assistant",
            "content": agent_response,
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": return_content},
            ],
        },
    ]
    for r_img in return_image_list:
        if check_white_image(r_img):
            continue
        r_img = maybe_resize_image_v2(r_img)
        r_img = encode_pil_image_to_base64(r_img)
        return_msgs[1]["content"].append(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{r_img}"}}
        )

    return return_msgs
