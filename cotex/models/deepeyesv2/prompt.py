# Modified for cotex: retained the DeepEyesV2 training delimiters and observation template.
# See LICENSE in the repository root for upstream terms.

AGENT_CONFIG = {
    "return_template": "Code execution result:\nstdout:\n```\n{stdout}\n```\n\nstderr:\n```\n{stderr}\n```\n\nImages:\n",
    "code_prefix": "<code>",
    "code_suffix": "</code>",
    "python_prefix": "```python",
    "python_suffix": "```"
}
