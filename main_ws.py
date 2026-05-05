import os
import time
import json
import argparse

import os.path as osp
from tqdm import tqdm

from autogen import (
    GroupChat,
    UserProxyAgent,
    ConversableAgent,
    AssistantAgent,
    GroupChatManager,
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
        "--query_model_name",
        type=str,
        default="x_gpt4o",
        choices=model_tags,
        help="the llm models",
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
        "--num_specialists", type=int, default=3, help="number of experts"
    )
    parser.add_argument("--n_round", type=int, default=13, help="attempt_vote")
    parser.add_argument("--query_round", type=int, default=1, help="query times")

    args = parser.parse_args()

    return args





@simple_retry(max_attempts=100, delay=1, non_retry_exceptions=(NonRetryableCaseError,))
def process_single_case(
    args, dataset, idx, output_dir, model_config, query_model_config
):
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
    identify = f"{args.num_specialists}-{args.n_round}"

    output_dir = osp.join(
        output_dir,
        "MAC_WS",
        args.stage,
        args.model_name,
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

    coordinator = ConversableAgent(
        "Medical_Coordinator",
        system_message="You are a Medical Coordinator. Your role is to provide the patient's medical history and ask questions to determine the appropriate specialist. You should seek clarification and ensure all relevant information is covered.",
        llm_config=query_model_config,
        human_input_mode="NEVER",  # Never ask for human input.
    )

    consultant = ConversableAgent(
        "Senior_Medical_Consultant",
        system_message="You are a Senior Medical Consultant. Your role is to answer the Medical Coordinator's questions, recommend the appropriate specialist based on the medical history provided, and correct any misconceptions.",
        llm_config=query_model_config,
        human_input_mode="NEVER",  # Never ask for human input.
    )

    consultant_message = get_consultant_message(case_presentation, int(args.num_specialists))

    result = coordinator.initiate_chat(
        consultant, message=consultant_message, max_turns=args.query_round
    )
    context = f"main_ws case {case_crl}"
    chat_history = getattr(result, "chat_history", None) or []
    if not chat_history:
        raise NonRetryableCaseError(
            f"{context} specialist selection: chat_history is empty."
        )
    latest_content = chat_history[-1].get("content") if isinstance(chat_history[-1], dict) else None
    if not latest_content:
        raise NonRetryableCaseError(
            f"{context} specialist selection: last message content is empty. "
            f"Recent messages: {summarize_chat_history(chat_history)}"
        )
    try:
        specialist_payload = prase_json(latest_content)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        truncated = latest_content.replace("\n", " ").strip()
        if len(truncated) > 300:
            truncated = f"{truncated[:297]}..."
        raise NonRetryableCaseError(
            f"{context} specialist selection: failed to parse JSON payload: {truncated}"
        ) from exc
    top_k_specialists = require_specialist_payload(
        specialist_payload,
        expected_count=args.num_specialists,
        context=f"{context} specialist selection",
    )
    selection_cost = safe_total_cost_from_result_cost(getattr(result, "cost", None))
    if selection_cost == 0:
        print(f"[warn] {context} specialist selection: missing usage cost, defaulting to 0.")
    case_cost += selection_cost

    Docs = []
    for specialist in top_k_specialists:
        name = specialist.replace(" ", "_")
        doc_system_message = get_doc_system_message(
            doctor_name=name, stage=args.stage)

        Doc = AssistantAgent(
            name=name,
            llm_config=model_config,
            system_message=doc_system_message,
        )
        Docs.append(Doc)


    supervisor_system_message = get_supervisor_system_message(
        stage=args.stage, use_specialist=True, specialists=top_k_specialists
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
        speaker_selection_method="auto",  #"auto" or "round_robin": 下一个发言者以循环方式选择，即按照agents中提供的顺序进行迭代.  效果不太理想，需要更改prompt
        admin_name="Critic",
        select_speaker_auto_verbose=False,
        allow_repeat_speaker=True,
        send_introductions=False,
        max_retries_for_selecting_speaker=args.n_round // (1 + args.num_specialists),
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

    #case cost
    for agent in agents:
        usage_summary = getattr(getattr(agent, "client", None), "total_usage_summary", None)
        case_cost += safe_total_cost_from_summary(usage_summary)
        
    # Save the complete conversation
    conversation_path = osp.join(output_dir, conversation_name)
    with open(conversation_path, "w") as file:
        json.dump(output.chat_history, file, indent=4)

    syn_report = require_final_diagnosis_message(
        output.chat_history,
        context=f"{context} final parse",
    )

    try:
        json_output = prase_json(syn_report)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise NonRetryableCaseError(
            f"{context} final parse: final diagnosis payload is not valid JSON. "
            f"Recent messages: {summarize_chat_history(output.chat_history)}"
        ) from exc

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

    query_filter_criteria = {
        "tags": [args.query_model_name],
    }

    filter_criteria = {
        "tags": [args.model_name],
    }


    query_config_list = config_list_from_json(
        env_or_file=args.config, filter_dict=query_filter_criteria
    )

    config_list = config_list_from_json(
        env_or_file=args.config, filter_dict=filter_criteria
    )



    query_model_config = {
        "cache_seed": None,
        "temperature": 0,
        "config_list": query_config_list,
        "timeout": 120,
    }

    model_config = {
        "cache_seed": None,
        "temperature": 1,
        "config_list": config_list,
        "timeout": 300,
    }


    dataset = MedDataset(dataname=args.dataset_name)

    data_len = len(dataset)

    output_dir = args.output_dir

    for idx in tqdm(range(data_len)):
        try:
            process_single_case(
                args, dataset, idx, output_dir, model_config, query_model_config
            )
        except Exception as e:
            print(f"Failed to process case {idx} after all attempts: {str(e)}")
            continue


if __name__ == "__main__":
    main()
