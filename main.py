import os

import time
import json
import argparse
import traceback

import os.path as osp
from tqdm import tqdm

from autogen import (
    GroupChat,
    UserProxyAgent,
    GroupChatManager,
    AssistantAgent,
    config_list_from_json,
)

from utils import *

def parse_args():
    default_config = "configs/config_list.json"
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=str, default=default_config)
    config_args, _ = config_parser.parse_known_args()
    model_tags = load_model_tags(config_args.config, fallback_tags=DEFAULT_MODEL_TAGS)

    parser = argparse.ArgumentParser(description="Medagents Setting")
    parser.add_argument(
        "--config",
        type=str,
        default=default_config,
        help="the llm models' config file",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="x_gpt35_turbo",
        choices=model_tags,
        help="the llm models",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="rare_disease_302",
        choices=["rare_disease_302"],
        help="choice different dataset",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="inital",
        choices=["inital", "follow_up"],
        help="choice different stages",
    )
    parser.add_argument(
        "--times",
        type=int,
        default=1,
        choices=[1, 2, 3],
        help="choice different stages",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output",
        help="log file",
    )
    parser.add_argument(
        "--output_model_name",
        type=str,
        default=None,
        help="directory name to use under output; defaults to model_name",
    )
    parser.add_argument("--num_doctors", type=int, default=3, help="number of experts")
    parser.add_argument("--n_round", type=int, default=13, help="attempt_vote")
    parser.add_argument(
        "--case_start",
        type=int,
        default=0,
        help="inclusive start index for dataset slicing",
    )
    parser.add_argument(
        "--case_end",
        type=int,
        default=None,
        help="exclusive end index for dataset slicing; defaults to dataset length",
    )

    args = parser.parse_args()

    return args


def resolve_case_range(args, data_len):
    case_start = args.case_start
    case_end = data_len if args.case_end is None else args.case_end

    if case_start < 0:
        raise ValueError("case_start must be >= 0")
    if case_end > data_len:
        raise ValueError("case_end must be <= data_len")
    if case_start > case_end:
        raise ValueError("case_start must be <= case_end")

    return case_start, case_end


def resolve_output_model_name(args):
    return args.output_model_name or args.model_name


# @simple_retry(max_attempts=100, delay=1)
def process_single_case(args, dataset, idx, output_dir, model_config):
    case_cost = 0.0
    case_info = {}

    (
        case_type,
        case_name,
        case_crl,
        case_initial_presentation,
        case_follow_up_presentation,
    ) = dataset[idx]

    json_name = f"{case_crl}.json"
    conversation_name = f"{case_crl}_conversation.json"
    identify = f"{args.num_doctors}-{args.n_round}"

    output_dir = osp.join(
        output_dir,
        "MAC",
        args.stage,
        resolve_output_model_name(args),
        identify,
        str(args.times),
    )

    if not osp.exists(output_dir):
        os.makedirs(output_dir)

    file_names = os.listdir(output_dir)

    json_files = [file for file in file_names if file.endswith(".json")]

    if json_name in json_files and conversation_name in json_files:
        return

    if args.stage == "inital":
        case_presentation = case_initial_presentation
    elif args.stage == "follow_up":
        case_presentation = case_follow_up_presentation
    else:
        raise NotImplementedError

    Docs = []
    for index in range(args.num_doctors):
        name = f"Doctor{index}"
        doc_system_message = get_doc_system_message(
            doctor_name=name, stage=args.stage)

        Doc = AssistantAgent(
            name=name,
            llm_config=model_config,
            system_message=doc_system_message,
        )
        Docs.append(Doc)

    supervisor_system_message = get_supervisor_system_message(
        stage=args.stage, use_specialist=False
    )

    Supervisor = AssistantAgent(
        name="Supervisor",
        llm_config=model_config,
        system_message=supervisor_system_message,
    )

    agents = Docs + [Supervisor]
    groupchat = GroupChat(
        agents=agents,
        messages=[],
        max_round=args.n_round,
        speaker_selection_method="auto",  # "auto" or "round_robin": 下一个发言者以循环方式选择，即按照agents中提供的顺序进行迭代.  效果不太理想，需要更改prompt
        admin_name="Supervisor",
        select_speaker_auto_verbose=False,
        allow_repeat_speaker=True,
        send_introductions=False,
        max_retries_for_selecting_speaker=args.n_round // (1 + args.num_doctors),
    )

    time.sleep(5)
    manager = GroupChatManager(
        groupchat=groupchat,
        llm_config=model_config,
        is_termination_msg=lambda x: x.get("content", "").find("TERMINATE") >= 0,
    )
    inital_message = get_inital_message(patient_history=case_presentation, stage=args.stage)

    output = Supervisor.initiate_chat(
        manager,
        message=inital_message,
    )
    # case cost
    for agent in agents:
        usage_summary = getattr(getattr(agent, "client", None), "total_usage_summary", None) or {}
        case_cost += usage_summary.get("total_cost", 0) or 0
    # Save the complete conversation
    conversation_path = osp.join(output_dir, conversation_name)
    with open(conversation_path, "w") as file:
        json.dump(output.chat_history, file, indent=4)
    critic_output = [
        item
        for i, item in enumerate(output.chat_history)
        if item.get("name") == None
        and '"Most Likely Diagnosis":' in (item.get("content") or "")
    ]

    if not critic_output:
        raise ValueError("No final diagnosis JSON found in chat history.")

    syn_report = critic_output[-1]["content"]

    json_output = prase_json(syn_report)

    case_info["Type"] = case_type
    case_info["Crl"] = case_crl
    case_info["Cost"] = case_cost
    case_info["Presentation"] = case_presentation
    case_info["Name"] = case_name
    case_info["Most Likely"] = json_output.get("Most Likely Diagnosis")
    case_info["Other Possible"] = json_output.get("Differential") or json_output.get(
        "Differential Diagnosis"
    )

    if args.stage == "inital":
        case_info["Recommend Tests"] = json_output.get(
            "Recommend Tests"
        ) or json_output.get("Recommended Tests")

    recorder_path = osp.join(output_dir, json_name)
    with open(recorder_path, "w") as file:
        json.dump(case_info, file, indent=4)


def main():
    args = parse_args()

    filter_criteria = {
        "tags": [args.model_name],
    }

    config_list = config_list_from_json(
        env_or_file=args.config, filter_dict=filter_criteria
    )

    model_config = {
        "cache_seed": None,
        "temperature": 1,
        "config_list": config_list,
        "timeout": 300,
    }

    dataset = MedDataset(dataname=args.dataset_name)

    data_len = len(dataset)
    case_start, case_end = resolve_case_range(args, data_len)

    output_dir = args.output_dir

    for idx in tqdm(range(case_start, case_end)):
        try:
            process_single_case(args, dataset, idx, output_dir, model_config)
        except Exception as e:
            print(f"Failed to process case {idx} after all attempts: {str(e)}")
            traceback.print_exc()
            continue


if __name__ == "__main__":
    main()

