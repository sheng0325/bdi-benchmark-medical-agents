import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_BENCHMARK = ROOT / "bdi_bench" / "run" / "run_benchmark.sh"
RUN_BENCHMARK_V2 = ROOT / "bdi_bench" / "run" / "run_benchmark_v2.sh"
RUN_GT_PROXY = ROOT / "bdi_bench" / "run" / "run_gt_proxy.sh"
RUN_AGENT_PROXY = ROOT / "bdi_bench" / "run" / "run_agent_proxy.sh"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _default_value(text: str, name: str) -> str:
    match = re.search(rf'^{name}="\$\{{{name}:-([^}}]+)\}}"$', text, re.MULTILINE)
    assert match, f"{name} default assignment missing"
    return match.group(1)


def _session_api_keys(text: str) -> list[str]:
    match = re.search(r"SESSION_API_KEYS=\(\n(?P<body>.*?)\n\)", text, re.DOTALL)
    assert match, "SESSION_API_KEYS array missing"
    return re.findall(r'"([^"]+)"', match.group("body"))


def test_benchmark_mirrors_agent_proxy_extraction_defaults():
    benchmark = _text(RUN_BENCHMARK)
    agent_proxy = _text(RUN_AGENT_PROXY)

    for name in [
        "GT_MAX_RETRIES",
        "GT_RETRY_COOLDOWN_INITIAL",
        "GT_RETRY_COOLDOWN_MAX",
        "AGENT_MAX_BELIEFS_PER_TURN",
        "AGENT_BELIEF_MIN_OVERLAP",
        "AGENT_PARTIAL_TAU",
        "AGENT_RETRY_COOLDOWN_INITIAL",
        "AGENT_RETRY_COOLDOWN_MAX",
        "AGENT_JUDGE_REQUEST_INTERVAL",
    ]:
        if name.startswith("AGENT_"):
            assert _default_value(benchmark, name) == _default_value(agent_proxy, name)
        else:
            assert _default_value(benchmark, name)


def test_benchmark_contains_gt_proxy_and_repeatability_parameters_and_stages():
    benchmark = _text(RUN_BENCHMARK)
    gt_proxy = _text(RUN_GT_PROXY)

    for name in [
        "HARD_FAIL_POLICY",
        "GT_PROXY_JUDGE_MODE",
        "JUDGE_MODEL_TAG",
        "JUDGE_REQUEST_INTERVAL",
        "JUDGE_MAX_RETRIES",
        "JUDGE_TEMPERATURE",
        "REPEAT_MODEL_TAG",
        "REPEAT_REQUEST_INTERVAL",
        "REPEAT_K",
        "REPEAT_SAMPLE_SIZE",
        "SKIP_REPEAT",
    ]:
        assert _default_value(benchmark, name) == _default_value(gt_proxy, name)

    assert "STAGE_ORDER=(gt_extract gt_proxy repeatability agent_extract agent_proxy compare metrics benchmark_summary)" in benchmark
    assert "run_parallel_gt_proxy" in benchmark
    assert "repeat_extract_gt_bdi.sh" in benchmark


def test_benchmark_uses_gt_extract_pool_by_default():
    benchmark = _text(RUN_BENCHMARK)

    assert _default_value(benchmark, "LLM_POOL_MODE") == "1"
    assert _default_value(benchmark, "LLM_POOL_TASK_MAX_ATTEMPTS") == "5"
    assert _default_value(benchmark, "LLM_POOL_RETRY_COOLDOWN_INITIAL") == "10"
    assert _default_value(benchmark, "LLM_POOL_RETRY_COOLDOWN_MAX") == "60"
    assert _default_value(benchmark, "LLM_POOL_REQUEST_INTERVAL") == "0.5"
    assert _default_value(benchmark, "LLM_POOL_PROGRESS_INTERVAL") == "10"
    assert 'if [ "$LLM_POOL_MODE" = "1" ]; then' in benchmark
    assert "python3 -m bdi_bench.gt_extract_pool" in benchmark
    assert "--checkpoint-path \"${output_dir}/gt_extract_tasks.jsonl\"" in benchmark


def test_benchmark_suppresses_llm_retry_logs_by_default():
    benchmark = _text(RUN_BENCHMARK)

    assert _default_value(benchmark, "BDI_LLM_LOG_RETRIES") == "0"
    assert "export RUN_MODE SPLIT_NAME MONITOR_INTERVAL BDI_LLM_LOG_RETRIES" in benchmark


def test_benchmark_compare_pool_runs_under_progress_panel():
    benchmark = _text(RUN_BENCHMARK)
    start = benchmark.index('if [ "$COMPARE_POOL_MODE" = "1" ]; then')
    end = benchmark.index('local worker_count="${#COMPARE_API_KEYS[@]}"', start)
    compare_pool_block = benchmark[start:end]

    assert "python3 -m bdi_bench.compare_pool" in compare_pool_block
    assert '>>"$main_log" 2>&1 &' in compare_pool_block
    assert 'while kill -0 "$pid" 2>/dev/null; do' in compare_pool_block
    assert 'bdi_render_progress' in compare_pool_block


def test_benchmark_uses_agent_extract_pool_in_pool_mode():
    benchmark = _text(RUN_BENCHMARK)
    extract_agent = _text(ROOT / "bdi_bench" / "run" / "extract_agent_bdi.sh")

    assert '[ "$LLM_POOL_MODE" = "1" ] && [ "$AGENT_EXTRACT_MODE" = "llm" ]' in benchmark
    assert 'LLM_POOL_KEY_TAGS_STR="$agent_pool_keys_str"' in benchmark
    assert "--llm_pool_mode" in extract_agent
    assert "--pool_task_max_attempts" in extract_agent
    assert "--key_tag" in extract_agent


def test_benchmark_uses_proxy_pools_in_pool_mode():
    benchmark = _text(RUN_BENCHMARK)

    assert 'if [ "$LLM_POOL_MODE" = "1" ] && [ "$GT_PROXY_JUDGE_MODE" = "hybrid" ]; then' in benchmark
    assert "python3 -m bdi_bench.gt_quality_eval" in benchmark
    assert "--pool_mode" in benchmark
    assert "--checkpoint_path \"${output_dir}/judge_tasks.jsonl\"" in benchmark
    assert 'if [ "$LLM_POOL_MODE" = "1" ] && [ "$judge_mode" = "hybrid" ]; then' in benchmark
    assert "python3 -m bdi_bench.agent_semantic_eval" in benchmark
    assert "--checkpoint_path \"${output_dir}/semantic_judge_tasks.jsonl\"" in benchmark


def test_benchmark_can_skip_proxy_stages_independently():
    benchmark = _text(RUN_BENCHMARK)
    gt_proxy = _text(RUN_GT_PROXY)
    agent_proxy = _text(RUN_AGENT_PROXY)

    assert _default_value(benchmark, "SKIP_GT_PROXY") == "0"
    assert _default_value(benchmark, "SKIP_AGENT_PROXY") == "0"
    assert 'if [ "$SKIP_GT_PROXY" = "1" ]; then' in benchmark
    assert 'bdi_skip_stage "gt_proxy" "$output_dir" "$summary_path"' in benchmark
    assert '[ "$SKIP_AGENT_PROXY" = "1" ] || [ "$ENABLE_AGENT_PROXY" != "1" ]' in benchmark
    assert 'bdi_skip_stage "agent_proxy" "$output_dir" "$summary_path"' in benchmark

    assert _default_value(gt_proxy, "SKIP_GT_PROXY") == "0"
    assert 'if [ "$SKIP_GT_PROXY" = "1" ]; then' in gt_proxy
    assert 'bdi_skip_stage "gt_proxy" "$output_dir" "$summary_path"' in gt_proxy

    assert _default_value(agent_proxy, "SKIP_AGENT_PROXY") == "0"
    assert '[ "$SKIP_AGENT_PROXY" = "1" ] || [ "$ENABLE_AGENT_PROXY" != "1" ]' in agent_proxy
    assert 'bdi_skip_stage "agent_proxy" "$output_dir" "$summary_path"' in agent_proxy


def test_entrypoints_define_400_explicit_zhongzhuan_session_keys():
    expected_first = "zhongzhuan-deepseek-v3.2-001"
    expected_last = "zhongzhuan-deepseek-v3.2-400"

    for path in [RUN_BENCHMARK, RUN_GT_PROXY, RUN_AGENT_PROXY]:
        text = _text(path)
        keys = _session_api_keys(text)

        assert len(keys) == 400
        assert keys[0] == expected_first
        assert keys[-1] == expected_last
        assert "for ((i =" not in text
        assert "printf -v tag" not in text

    agent_proxy = _text(RUN_AGENT_PROXY)
    assert 'AGENT_JUDGE_API_KEYS=("${SESSION_API_KEYS[@]}")' in agent_proxy


def test_benchmark_v2_defines_500_explicit_session_keys_and_pool_defaults():
    benchmark_v2 = _text(RUN_BENCHMARK_V2)
    keys = _session_api_keys(benchmark_v2)

    assert 'RUN_MODE="${RUN_MODE:-v2}"' in benchmark_v2
    assert len(keys) == 500
    assert keys[0] == "zhongzhuan-deepseek-v3.2-001"
    assert keys[-1] == "zhongzhuan-deepseek-v3.2-500"
    assert "for ((i =" not in benchmark_v2
    assert "printf -v tag" not in benchmark_v2
    assert 'GT_CLUSTER_API_KEYS=("${SESSION_API_KEYS[@]}")' in benchmark_v2
    assert 'AGENT_EXTRACT_API_KEYS=("${SESSION_API_KEYS[@]}")' in benchmark_v2
    assert 'REASONING_STEP_API_KEYS=("${SESSION_API_KEYS[@]}")' in benchmark_v2
    assert 'CLUSTER_COMPARE_API_KEYS=("${SESSION_API_KEYS[@]}")' in benchmark_v2
    assert _default_value(benchmark_v2, "LLM_POOL_MODE") == "1"
    assert _default_value(benchmark_v2, "LLM_POOL_TASK_MAX_ATTEMPTS") == "5"
    assert _default_value(benchmark_v2, "LLM_POOL_REQUEST_INTERVAL") == "0.5"


def test_benchmark_v2_runs_cluster_pipeline_with_pool_key_tags():
    benchmark_v2 = _text(RUN_BENCHMARK_V2)

    assert "STAGE_ORDER=(gt_cluster_extract agent_conversation_trace reasoning_step_extract cluster_compare cluster_metrics)" in benchmark_v2
    assert "bash \"${SCRIPT_DIR}/extract_gt_clusters.sh\"" in benchmark_v2
    assert "bash \"${SCRIPT_DIR}/build_agent_conversation_traces.sh\"" in benchmark_v2
    assert "bash \"${SCRIPT_DIR}/extract_agent_reasoning_steps.sh\"" in benchmark_v2
    assert "bash \"${SCRIPT_DIR}/compare_clusters.sh\"" in benchmark_v2
    assert "bash \"${SCRIPT_DIR}/eval_cluster_metrics.sh\"" in benchmark_v2
    assert 'LLM_POOL_KEY_TAGS_STR="$gt_cluster_keys_str"' in benchmark_v2
    assert 'LLM_POOL_KEY_TAGS_STR="$reasoning_step_keys_str"' in benchmark_v2
    assert 'LLM_POOL_KEY_TAGS_STR="$cluster_compare_keys_str"' in benchmark_v2
    assert 'MODEL_TAG="$model_tag"' in benchmark_v2
    assert 'GT_CLUSTER_PATH="${RUN_ROOT}/gt_cluster_extract/gt_clusters.jsonl"' in benchmark_v2
    assert 'AGENT_TRACES_PATH="${RUN_ROOT}/agent_conversation_trace/agent_conversation_traces.jsonl"' in benchmark_v2
    assert 'CLUSTER_COMPARISON_PATH="${RUN_ROOT}/cluster_compare/cluster_comparison.jsonl"' in benchmark_v2
    assert "local -n" not in benchmark_v2


def test_benchmark_v2_drops_agent_semantic_count_knobs():
    benchmark_v2 = _text(RUN_BENCHMARK_V2)

    assert "AGENT_MAX_BELIEFS_PER_TURN" not in benchmark_v2
    assert "AGENT_EVIDENCE_CONTEXT_TOP_K" not in benchmark_v2
    assert "AGENT_CANDIDATE_TOP_K" not in benchmark_v2
    assert "AGENT_BELIEF_MIN_OVERLAP" not in benchmark_v2


def test_benchmark_v2_stage_controls_gt_and_agent_inputs_separately():
    benchmark_v2 = _text(RUN_BENCHMARK_V2)

    assert 'BENCHMARK_STAGE="${BENCHMARK_STAGE:-inital}"' in benchmark_v2
    assert 'INITIAL_AGENT_INPUT_DIR="${INITIAL_AGENT_INPUT_DIR:-output/MAC/inital/deepseek-chat/4-10/1}"' in benchmark_v2
    assert 'FOLLOWUP_AGENT_INPUT_DIR="${FOLLOWUP_AGENT_INPUT_DIR:-output/MAC/follow_up/zhongzhuan-deepseek-v3.2-001/3-13/1}"' in benchmark_v2
    assert 'STAGE_FILTER="$BENCHMARK_STAGE"' in benchmark_v2
    assert 'INPUT_DIR="$AGENT_INPUT_DIR"' in benchmark_v2


def test_benchmark_v2_case_limit_truncates_shared_case_ids_before_all_stages():
    benchmark_v2 = _text(RUN_BENCHMARK_V2)

    assert 'CASE_LIMIT="${CASE_LIMIT:-0}"' in benchmark_v2
    assert "apply_case_limit" in benchmark_v2
    assert 'head -n "$CASE_LIMIT" "$CASE_IDS_FILE" > "$limited_case_ids_file"' in benchmark_v2
    call_line = "apply_case_limit\n\n"
    prepare_line = 'bdi_prepare_case_ids "$SPLIT_NAME" "${RUN_ROOT}/manifest/${SPLIT_NAME}_case_ids.txt"'
    assert prepare_line in benchmark_v2
    assert call_line in benchmark_v2
    assert benchmark_v2.index(prepare_line) < benchmark_v2.index(call_line)
    assert benchmark_v2.rindex(call_line) < benchmark_v2.rindex("run_gt_cluster_extract")


def test_benchmark_v2_forwards_case_ids_file_to_gt_cluster_extraction():
    benchmark_v2 = _text(RUN_BENCHMARK_V2)
    extract_gt_clusters = _text(ROOT / "bdi_bench" / "run" / "extract_gt_clusters.sh")

    assert 'CASE_IDS_FILE="$CASE_IDS_FILE"' in benchmark_v2
    assert 'CASE_IDS_FILE="${CASE_IDS_FILE:-}"' in extract_gt_clusters
    assert '--case-ids-file "$CASE_IDS_FILE"' in extract_gt_clusters
    assert '--case_ids_file "$CASE_IDS_FILE"' in extract_gt_clusters
