from bdi_bench.batch_progress import parse_batch_log


def test_parse_batch_log_reads_prepare_pairs_progress():
    text = """
Prepare pairs: 100%|██████████| 151/151 [00:00<00:00, 1469.00case/s]
Pipeline:  20%|██        | 1/5 [00:00<00:00,  6.08step/s]
""".strip()

    parsed = parse_batch_log(text)

    assert parsed["stage"] == "Pipeline"
    assert parsed["current"] == 1
    assert parsed["total"] == 5


def test_parse_batch_log_prefers_latest_llm_extract_progress():
    text = """
LLM Extract:   0%|          | 1/473 [00:26<3:29:43, 26.66s/turn, case=11310999, stage=inital, turn=1]
LLM Extract:   1%|▏         | 6/473 [05:33<7:41:47, 59.33s/turn, case=33455599, stage=inital, turn=2]
""".strip()

    parsed = parse_batch_log(text)

    assert parsed["stage"] == "LLM Extract"
    assert parsed["current"] == 6
    assert parsed["total"] == 473
    assert parsed["case_id"] == "33455599"
    assert parsed["turn"] == 2
    assert parsed["raw_line"].startswith("LLM Extract:")


def test_parse_batch_log_returns_unknown_when_no_progress_line():
    parsed = parse_batch_log("Model config written: /tmp/model_config.json")

    assert parsed["stage"] == "Unknown"
    assert parsed["current"] is None
    assert parsed["total"] is None
