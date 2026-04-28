import importlib
import sys
import types

import pytest


def _install_autogen_stub():
    stub = types.ModuleType("autogen")
    for name in [
        "GroupChat",
        "UserProxyAgent",
        "ConversableAgent",
        "AssistantAgent",
        "GroupChatManager",
    ]:
        setattr(stub, name, type(name, (), {}))
    stub.config_list_from_json = lambda *args, **kwargs: []
    sys.modules["autogen"] = stub


def _parse_args(module_name, argv):
    _install_autogen_stub()
    sys.modules.pop(module_name, None)
    module = importlib.import_module(module_name)
    original_argv = sys.argv
    sys.argv = [f"{module_name}.py", *argv]
    try:
        return module.parse_args()
    finally:
        sys.argv = original_argv


@pytest.mark.parametrize(
    ("module_name", "argv"),
    [
        (
            "main_ws",
            [
                "--config",
                "configs/config_list.json",
                "--query_model_name",
                "zhongzhuan-deepseek-v3.2-003",
                "--model_name",
                "zhongzhuan-deepseek-v3.2-003",
            ],
        ),
        (
            "main_wo_supr",
            [
                "--config",
                "configs/config_list.json",
                "--model_name",
                "zhongzhuan-deepseek-v3.2-003",
            ],
        ),
        (
            "main",
            [
                "--config",
                "configs/config_list.json",
                "--model_name",
                "zhongzhuan-deepseek-v3.2-003",
            ],
        ),
    ],
)
def test_parse_args_accepts_model_tags_from_config(module_name, argv):
    args = _parse_args(module_name, argv)

    assert args.model_name == "zhongzhuan-deepseek-v3.2-003"
    if "--query_model_name" in argv:
        assert args.query_model_name == "zhongzhuan-deepseek-v3.2-003"
