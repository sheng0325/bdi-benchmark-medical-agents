import importlib
import sys
import types

import pytest
from argparse import Namespace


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


def _load_module(module_name):
    _install_autogen_stub()
    sys.modules.pop(module_name, None)
    return importlib.import_module(module_name)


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


def test_main_parse_args_accepts_case_range_flags():
    args = _parse_args(
        "main",
        [
            "--config",
            "configs/config_list.json",
            "--model_name",
            "zhongzhuan-deepseek-v3.2-003",
            "--case_start",
            "10",
            "--case_end",
            "25",
        ],
    )

    assert args.case_start == 10
    assert args.case_end == 25


def test_main_parse_args_accepts_output_model_name():
    args = _parse_args(
        "main",
        [
            "--config",
            "configs/config_list.json",
            "--model_name",
            "zhongzhuan-deepseek-v3.2-003",
            "--output_model_name",
            "deepseek-chat-parallel",
        ],
    )

    assert args.output_model_name == "deepseek-chat-parallel"


def test_resolve_case_range_defaults_to_full_dataset():
    module = _load_module("main")

    assert module.resolve_case_range(Namespace(case_start=0, case_end=None), 302) == (0, 302)


def test_resolve_output_model_name_defaults_to_model_name():
    module = _load_module("main")

    assert (
        module.resolve_output_model_name(
            Namespace(model_name="zhongzhuan-deepseek-v3.2-003", output_model_name=None)
        )
        == "zhongzhuan-deepseek-v3.2-003"
    )


def test_resolve_output_model_name_prefers_explicit_override():
    module = _load_module("main")

    assert (
        module.resolve_output_model_name(
            Namespace(
                model_name="zhongzhuan-deepseek-v3.2-003",
                output_model_name="deepseek-chat-parallel",
            )
        )
        == "deepseek-chat-parallel"
    )


def test_resolve_case_range_accepts_partial_slice():
    module = _load_module("main")

    assert module.resolve_case_range(Namespace(case_start=10, case_end=25), 302) == (10, 25)


@pytest.mark.parametrize(
    ("case_start", "case_end", "message"),
    [
        (-1, None, "case_start"),
        (0, 400, "case_end"),
        (25, 10, "case_start"),
    ],
)
def test_resolve_case_range_rejects_invalid_ranges(case_start, case_end, message):
    module = _load_module("main")

    with pytest.raises(ValueError, match=message):
        module.resolve_case_range(
            Namespace(case_start=case_start, case_end=case_end),
            302,
        )
