#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

# ======================================================================
# Cluster-aware BDI Benchmark v2 entrypoint
# ======================================================================
#
# Pipeline:
#   gt_cluster_extract -> agent_conversation_trace -> reasoning_step_extract -> cluster_compare -> cluster_metrics
#
# API key wiring intentionally mirrors run_benchmark.sh:
#   - SESSION_API_KEYS is the shared session pool.
#   - GT_CLUSTER_API_KEYS / REASONING_STEP_API_KEYS / CLUSTER_COMPARE_API_KEYS
#     default to SESSION_API_KEYS.
#   - LLM_POOL_MODE=1 uses request-level API-key pooling.
#   - COMPARE_API_KEYS_FILE can provide newline-delimited config tags for judge stages.
#
# v2 keeps its own explicit 500-key session list so this benchmark entrypoint
# is self-contained and can use zhongzhuan-deepseek-v3.2-001..500 directly.
# ======================================================================

# ======================================================================
# Run selection knobs
# ======================================================================
# RUN_MODE: label used by common.sh when creating the run root. Changing it
#   separates output directories, but does not change metric formulas.
RUN_MODE="${RUN_MODE:-v2}"
# SPLIT_NAME: case split to evaluate, for example confirmatory or pilot.
#   CASE_IDS_FILE from common.sh can still override the exact case list.
SPLIT_NAME="${SPLIT_NAME:-confirmatory}"
# CASE_LIMIT: 0 means run the full selected split. Set a positive number for
# smoke tests; the generated CASE_IDS_FILE is truncated before all stages so GT
# and agent extraction evaluate the same first N case IDs.
CASE_LIMIT="${CASE_LIMIT:-0}"
# MONITOR_INTERVAL: seconds between progress monitor refreshes.
MONITOR_INTERVAL="${MONITOR_INTERVAL:-10}"
# BDI_LLM_LOG_RETRIES: set to 1 when you want detailed retry logs.
BDI_LLM_LOG_RETRIES="${BDI_LLM_LOG_RETRIES:-0}"
# BENCHMARK_STAGE: choose the stage evaluated in this run.
#   Use "inital" for Initial Presentation and "follow_up" for Follow-up.
#   This controls both GT stage filtering and the default agent source dir.
#   The misspelling "inital" is preserved for compatibility with v1 data.
BENCHMARK_STAGE="${BENCHMARK_STAGE:-inital}"

# Explicit v2 session API-key config tags. Keep this list literal for auditability;
# do not replace it with a loop, because tests and run manifests should show the
# exact pool available to this benchmark entrypoint.
SESSION_API_KEYS=(
    "zhongzhuan-deepseek-v3.2-001"
    "zhongzhuan-deepseek-v3.2-002"
    "zhongzhuan-deepseek-v3.2-003"
    "zhongzhuan-deepseek-v3.2-004"
    "zhongzhuan-deepseek-v3.2-005"
    "zhongzhuan-deepseek-v3.2-006"
    "zhongzhuan-deepseek-v3.2-007"
    "zhongzhuan-deepseek-v3.2-008"
    "zhongzhuan-deepseek-v3.2-009"
    "zhongzhuan-deepseek-v3.2-010"
    "zhongzhuan-deepseek-v3.2-011"
    "zhongzhuan-deepseek-v3.2-012"
    "zhongzhuan-deepseek-v3.2-013"
    "zhongzhuan-deepseek-v3.2-014"
    "zhongzhuan-deepseek-v3.2-015"
    "zhongzhuan-deepseek-v3.2-016"
    "zhongzhuan-deepseek-v3.2-017"
    "zhongzhuan-deepseek-v3.2-018"
    "zhongzhuan-deepseek-v3.2-019"
    "zhongzhuan-deepseek-v3.2-020"
    "zhongzhuan-deepseek-v3.2-021"
    "zhongzhuan-deepseek-v3.2-022"
    "zhongzhuan-deepseek-v3.2-023"
    "zhongzhuan-deepseek-v3.2-024"
    "zhongzhuan-deepseek-v3.2-025"
    "zhongzhuan-deepseek-v3.2-026"
    "zhongzhuan-deepseek-v3.2-027"
    "zhongzhuan-deepseek-v3.2-028"
    "zhongzhuan-deepseek-v3.2-029"
    "zhongzhuan-deepseek-v3.2-030"
    "zhongzhuan-deepseek-v3.2-031"
    "zhongzhuan-deepseek-v3.2-032"
    "zhongzhuan-deepseek-v3.2-033"
    "zhongzhuan-deepseek-v3.2-034"
    "zhongzhuan-deepseek-v3.2-035"
    "zhongzhuan-deepseek-v3.2-036"
    "zhongzhuan-deepseek-v3.2-037"
    "zhongzhuan-deepseek-v3.2-038"
    "zhongzhuan-deepseek-v3.2-039"
    "zhongzhuan-deepseek-v3.2-040"
    "zhongzhuan-deepseek-v3.2-041"
    "zhongzhuan-deepseek-v3.2-042"
    "zhongzhuan-deepseek-v3.2-043"
    "zhongzhuan-deepseek-v3.2-044"
    "zhongzhuan-deepseek-v3.2-045"
    "zhongzhuan-deepseek-v3.2-046"
    "zhongzhuan-deepseek-v3.2-047"
    "zhongzhuan-deepseek-v3.2-048"
    "zhongzhuan-deepseek-v3.2-049"
    "zhongzhuan-deepseek-v3.2-050"
    "zhongzhuan-deepseek-v3.2-051"
    "zhongzhuan-deepseek-v3.2-052"
    "zhongzhuan-deepseek-v3.2-053"
    "zhongzhuan-deepseek-v3.2-054"
    "zhongzhuan-deepseek-v3.2-055"
    "zhongzhuan-deepseek-v3.2-056"
    "zhongzhuan-deepseek-v3.2-057"
    "zhongzhuan-deepseek-v3.2-058"
    "zhongzhuan-deepseek-v3.2-059"
    "zhongzhuan-deepseek-v3.2-060"
    "zhongzhuan-deepseek-v3.2-061"
    "zhongzhuan-deepseek-v3.2-062"
    "zhongzhuan-deepseek-v3.2-063"
    "zhongzhuan-deepseek-v3.2-064"
    "zhongzhuan-deepseek-v3.2-065"
    "zhongzhuan-deepseek-v3.2-066"
    "zhongzhuan-deepseek-v3.2-067"
    "zhongzhuan-deepseek-v3.2-068"
    "zhongzhuan-deepseek-v3.2-069"
    "zhongzhuan-deepseek-v3.2-070"
    "zhongzhuan-deepseek-v3.2-071"
    "zhongzhuan-deepseek-v3.2-072"
    "zhongzhuan-deepseek-v3.2-073"
    "zhongzhuan-deepseek-v3.2-074"
    "zhongzhuan-deepseek-v3.2-075"
    "zhongzhuan-deepseek-v3.2-076"
    "zhongzhuan-deepseek-v3.2-077"
    "zhongzhuan-deepseek-v3.2-078"
    "zhongzhuan-deepseek-v3.2-079"
    "zhongzhuan-deepseek-v3.2-080"
    "zhongzhuan-deepseek-v3.2-081"
    "zhongzhuan-deepseek-v3.2-082"
    "zhongzhuan-deepseek-v3.2-083"
    "zhongzhuan-deepseek-v3.2-084"
    "zhongzhuan-deepseek-v3.2-085"
    "zhongzhuan-deepseek-v3.2-086"
    "zhongzhuan-deepseek-v3.2-087"
    "zhongzhuan-deepseek-v3.2-088"
    "zhongzhuan-deepseek-v3.2-089"
    "zhongzhuan-deepseek-v3.2-090"
    "zhongzhuan-deepseek-v3.2-091"
    "zhongzhuan-deepseek-v3.2-092"
    "zhongzhuan-deepseek-v3.2-093"
    "zhongzhuan-deepseek-v3.2-094"
    "zhongzhuan-deepseek-v3.2-095"
    "zhongzhuan-deepseek-v3.2-096"
    "zhongzhuan-deepseek-v3.2-097"
    "zhongzhuan-deepseek-v3.2-098"
    "zhongzhuan-deepseek-v3.2-099"
    "zhongzhuan-deepseek-v3.2-100"
    "zhongzhuan-deepseek-v3.2-101"
    "zhongzhuan-deepseek-v3.2-102"
    "zhongzhuan-deepseek-v3.2-103"
    "zhongzhuan-deepseek-v3.2-104"
    "zhongzhuan-deepseek-v3.2-105"
    "zhongzhuan-deepseek-v3.2-106"
    "zhongzhuan-deepseek-v3.2-107"
    "zhongzhuan-deepseek-v3.2-108"
    "zhongzhuan-deepseek-v3.2-109"
    "zhongzhuan-deepseek-v3.2-110"
    "zhongzhuan-deepseek-v3.2-111"
    "zhongzhuan-deepseek-v3.2-112"
    "zhongzhuan-deepseek-v3.2-113"
    "zhongzhuan-deepseek-v3.2-114"
    "zhongzhuan-deepseek-v3.2-115"
    "zhongzhuan-deepseek-v3.2-116"
    "zhongzhuan-deepseek-v3.2-117"
    "zhongzhuan-deepseek-v3.2-118"
    "zhongzhuan-deepseek-v3.2-119"
    "zhongzhuan-deepseek-v3.2-120"
    "zhongzhuan-deepseek-v3.2-121"
    "zhongzhuan-deepseek-v3.2-122"
    "zhongzhuan-deepseek-v3.2-123"
    "zhongzhuan-deepseek-v3.2-124"
    "zhongzhuan-deepseek-v3.2-125"
    "zhongzhuan-deepseek-v3.2-126"
    "zhongzhuan-deepseek-v3.2-127"
    "zhongzhuan-deepseek-v3.2-128"
    "zhongzhuan-deepseek-v3.2-129"
    "zhongzhuan-deepseek-v3.2-130"
    "zhongzhuan-deepseek-v3.2-131"
    "zhongzhuan-deepseek-v3.2-132"
    "zhongzhuan-deepseek-v3.2-133"
    "zhongzhuan-deepseek-v3.2-134"
    "zhongzhuan-deepseek-v3.2-135"
    "zhongzhuan-deepseek-v3.2-136"
    "zhongzhuan-deepseek-v3.2-137"
    "zhongzhuan-deepseek-v3.2-138"
    "zhongzhuan-deepseek-v3.2-139"
    "zhongzhuan-deepseek-v3.2-140"
    "zhongzhuan-deepseek-v3.2-141"
    "zhongzhuan-deepseek-v3.2-142"
    "zhongzhuan-deepseek-v3.2-143"
    "zhongzhuan-deepseek-v3.2-144"
    "zhongzhuan-deepseek-v3.2-145"
    "zhongzhuan-deepseek-v3.2-146"
    "zhongzhuan-deepseek-v3.2-147"
    "zhongzhuan-deepseek-v3.2-148"
    "zhongzhuan-deepseek-v3.2-149"
    "zhongzhuan-deepseek-v3.2-150"
    "zhongzhuan-deepseek-v3.2-151"
    "zhongzhuan-deepseek-v3.2-152"
    "zhongzhuan-deepseek-v3.2-153"
    "zhongzhuan-deepseek-v3.2-154"
    "zhongzhuan-deepseek-v3.2-155"
    "zhongzhuan-deepseek-v3.2-156"
    "zhongzhuan-deepseek-v3.2-157"
    "zhongzhuan-deepseek-v3.2-158"
    "zhongzhuan-deepseek-v3.2-159"
    "zhongzhuan-deepseek-v3.2-160"
    "zhongzhuan-deepseek-v3.2-161"
    "zhongzhuan-deepseek-v3.2-162"
    "zhongzhuan-deepseek-v3.2-163"
    "zhongzhuan-deepseek-v3.2-164"
    "zhongzhuan-deepseek-v3.2-165"
    "zhongzhuan-deepseek-v3.2-166"
    "zhongzhuan-deepseek-v3.2-167"
    "zhongzhuan-deepseek-v3.2-168"
    "zhongzhuan-deepseek-v3.2-169"
    "zhongzhuan-deepseek-v3.2-170"
    "zhongzhuan-deepseek-v3.2-171"
    "zhongzhuan-deepseek-v3.2-172"
    "zhongzhuan-deepseek-v3.2-173"
    "zhongzhuan-deepseek-v3.2-174"
    "zhongzhuan-deepseek-v3.2-175"
    "zhongzhuan-deepseek-v3.2-176"
    "zhongzhuan-deepseek-v3.2-177"
    "zhongzhuan-deepseek-v3.2-178"
    "zhongzhuan-deepseek-v3.2-179"
    "zhongzhuan-deepseek-v3.2-180"
    "zhongzhuan-deepseek-v3.2-181"
    "zhongzhuan-deepseek-v3.2-182"
    "zhongzhuan-deepseek-v3.2-183"
    "zhongzhuan-deepseek-v3.2-184"
    "zhongzhuan-deepseek-v3.2-185"
    "zhongzhuan-deepseek-v3.2-186"
    "zhongzhuan-deepseek-v3.2-187"
    "zhongzhuan-deepseek-v3.2-188"
    "zhongzhuan-deepseek-v3.2-189"
    "zhongzhuan-deepseek-v3.2-190"
    "zhongzhuan-deepseek-v3.2-191"
    "zhongzhuan-deepseek-v3.2-192"
    "zhongzhuan-deepseek-v3.2-193"
    "zhongzhuan-deepseek-v3.2-194"
    "zhongzhuan-deepseek-v3.2-195"
    "zhongzhuan-deepseek-v3.2-196"
    "zhongzhuan-deepseek-v3.2-197"
    "zhongzhuan-deepseek-v3.2-198"
    "zhongzhuan-deepseek-v3.2-199"
    "zhongzhuan-deepseek-v3.2-200"
    "zhongzhuan-deepseek-v3.2-201"
    "zhongzhuan-deepseek-v3.2-202"
    "zhongzhuan-deepseek-v3.2-203"
    "zhongzhuan-deepseek-v3.2-204"
    "zhongzhuan-deepseek-v3.2-205"
    "zhongzhuan-deepseek-v3.2-206"
    "zhongzhuan-deepseek-v3.2-207"
    "zhongzhuan-deepseek-v3.2-208"
    "zhongzhuan-deepseek-v3.2-209"
    "zhongzhuan-deepseek-v3.2-210"
    "zhongzhuan-deepseek-v3.2-211"
    "zhongzhuan-deepseek-v3.2-212"
    "zhongzhuan-deepseek-v3.2-213"
    "zhongzhuan-deepseek-v3.2-214"
    "zhongzhuan-deepseek-v3.2-215"
    "zhongzhuan-deepseek-v3.2-216"
    "zhongzhuan-deepseek-v3.2-217"
    "zhongzhuan-deepseek-v3.2-218"
    "zhongzhuan-deepseek-v3.2-219"
    "zhongzhuan-deepseek-v3.2-220"
    "zhongzhuan-deepseek-v3.2-221"
    "zhongzhuan-deepseek-v3.2-222"
    "zhongzhuan-deepseek-v3.2-223"
    "zhongzhuan-deepseek-v3.2-224"
    "zhongzhuan-deepseek-v3.2-225"
    "zhongzhuan-deepseek-v3.2-226"
    "zhongzhuan-deepseek-v3.2-227"
    "zhongzhuan-deepseek-v3.2-228"
    "zhongzhuan-deepseek-v3.2-229"
    "zhongzhuan-deepseek-v3.2-230"
    "zhongzhuan-deepseek-v3.2-231"
    "zhongzhuan-deepseek-v3.2-232"
    "zhongzhuan-deepseek-v3.2-233"
    "zhongzhuan-deepseek-v3.2-234"
    "zhongzhuan-deepseek-v3.2-235"
    "zhongzhuan-deepseek-v3.2-236"
    "zhongzhuan-deepseek-v3.2-237"
    "zhongzhuan-deepseek-v3.2-238"
    "zhongzhuan-deepseek-v3.2-239"
    "zhongzhuan-deepseek-v3.2-240"
    "zhongzhuan-deepseek-v3.2-241"
    "zhongzhuan-deepseek-v3.2-242"
    "zhongzhuan-deepseek-v3.2-243"
    "zhongzhuan-deepseek-v3.2-244"
    "zhongzhuan-deepseek-v3.2-245"
    "zhongzhuan-deepseek-v3.2-246"
    "zhongzhuan-deepseek-v3.2-247"
    "zhongzhuan-deepseek-v3.2-248"
    "zhongzhuan-deepseek-v3.2-249"
    "zhongzhuan-deepseek-v3.2-250"
    "zhongzhuan-deepseek-v3.2-251"
    "zhongzhuan-deepseek-v3.2-252"
    "zhongzhuan-deepseek-v3.2-253"
    "zhongzhuan-deepseek-v3.2-254"
    "zhongzhuan-deepseek-v3.2-255"
    "zhongzhuan-deepseek-v3.2-256"
    "zhongzhuan-deepseek-v3.2-257"
    "zhongzhuan-deepseek-v3.2-258"
    "zhongzhuan-deepseek-v3.2-259"
    "zhongzhuan-deepseek-v3.2-260"
    "zhongzhuan-deepseek-v3.2-261"
    "zhongzhuan-deepseek-v3.2-262"
    "zhongzhuan-deepseek-v3.2-263"
    "zhongzhuan-deepseek-v3.2-264"
    "zhongzhuan-deepseek-v3.2-265"
    "zhongzhuan-deepseek-v3.2-266"
    "zhongzhuan-deepseek-v3.2-267"
    "zhongzhuan-deepseek-v3.2-268"
    "zhongzhuan-deepseek-v3.2-269"
    "zhongzhuan-deepseek-v3.2-270"
    "zhongzhuan-deepseek-v3.2-271"
    "zhongzhuan-deepseek-v3.2-272"
    "zhongzhuan-deepseek-v3.2-273"
    "zhongzhuan-deepseek-v3.2-274"
    "zhongzhuan-deepseek-v3.2-275"
    "zhongzhuan-deepseek-v3.2-276"
    "zhongzhuan-deepseek-v3.2-277"
    "zhongzhuan-deepseek-v3.2-278"
    "zhongzhuan-deepseek-v3.2-279"
    "zhongzhuan-deepseek-v3.2-280"
    "zhongzhuan-deepseek-v3.2-281"
    "zhongzhuan-deepseek-v3.2-282"
    "zhongzhuan-deepseek-v3.2-283"
    "zhongzhuan-deepseek-v3.2-284"
    "zhongzhuan-deepseek-v3.2-285"
    "zhongzhuan-deepseek-v3.2-286"
    "zhongzhuan-deepseek-v3.2-287"
    "zhongzhuan-deepseek-v3.2-288"
    "zhongzhuan-deepseek-v3.2-289"
    "zhongzhuan-deepseek-v3.2-290"
    "zhongzhuan-deepseek-v3.2-291"
    "zhongzhuan-deepseek-v3.2-292"
    "zhongzhuan-deepseek-v3.2-293"
    "zhongzhuan-deepseek-v3.2-294"
    "zhongzhuan-deepseek-v3.2-295"
    "zhongzhuan-deepseek-v3.2-296"
    "zhongzhuan-deepseek-v3.2-297"
    "zhongzhuan-deepseek-v3.2-298"
    "zhongzhuan-deepseek-v3.2-299"
    "zhongzhuan-deepseek-v3.2-300"
    "zhongzhuan-deepseek-v3.2-301"
    "zhongzhuan-deepseek-v3.2-302"
    "zhongzhuan-deepseek-v3.2-303"
    "zhongzhuan-deepseek-v3.2-304"
    "zhongzhuan-deepseek-v3.2-305"
    "zhongzhuan-deepseek-v3.2-306"
    "zhongzhuan-deepseek-v3.2-307"
    "zhongzhuan-deepseek-v3.2-308"
    "zhongzhuan-deepseek-v3.2-309"
    "zhongzhuan-deepseek-v3.2-310"
    "zhongzhuan-deepseek-v3.2-311"
    "zhongzhuan-deepseek-v3.2-312"
    "zhongzhuan-deepseek-v3.2-313"
    "zhongzhuan-deepseek-v3.2-314"
    "zhongzhuan-deepseek-v3.2-315"
    "zhongzhuan-deepseek-v3.2-316"
    "zhongzhuan-deepseek-v3.2-317"
    "zhongzhuan-deepseek-v3.2-318"
    "zhongzhuan-deepseek-v3.2-319"
    "zhongzhuan-deepseek-v3.2-320"
    "zhongzhuan-deepseek-v3.2-321"
    "zhongzhuan-deepseek-v3.2-322"
    "zhongzhuan-deepseek-v3.2-323"
    "zhongzhuan-deepseek-v3.2-324"
    "zhongzhuan-deepseek-v3.2-325"
    "zhongzhuan-deepseek-v3.2-326"
    "zhongzhuan-deepseek-v3.2-327"
    "zhongzhuan-deepseek-v3.2-328"
    "zhongzhuan-deepseek-v3.2-329"
    "zhongzhuan-deepseek-v3.2-330"
    "zhongzhuan-deepseek-v3.2-331"
    "zhongzhuan-deepseek-v3.2-332"
    "zhongzhuan-deepseek-v3.2-333"
    "zhongzhuan-deepseek-v3.2-334"
    "zhongzhuan-deepseek-v3.2-335"
    "zhongzhuan-deepseek-v3.2-336"
    "zhongzhuan-deepseek-v3.2-337"
    "zhongzhuan-deepseek-v3.2-338"
    "zhongzhuan-deepseek-v3.2-339"
    "zhongzhuan-deepseek-v3.2-340"
    "zhongzhuan-deepseek-v3.2-341"
    "zhongzhuan-deepseek-v3.2-342"
    "zhongzhuan-deepseek-v3.2-343"
    "zhongzhuan-deepseek-v3.2-344"
    "zhongzhuan-deepseek-v3.2-345"
    "zhongzhuan-deepseek-v3.2-346"
    "zhongzhuan-deepseek-v3.2-347"
    "zhongzhuan-deepseek-v3.2-348"
    "zhongzhuan-deepseek-v3.2-349"
    "zhongzhuan-deepseek-v3.2-350"
    "zhongzhuan-deepseek-v3.2-351"
    "zhongzhuan-deepseek-v3.2-352"
    "zhongzhuan-deepseek-v3.2-353"
    "zhongzhuan-deepseek-v3.2-354"
    "zhongzhuan-deepseek-v3.2-355"
    "zhongzhuan-deepseek-v3.2-356"
    "zhongzhuan-deepseek-v3.2-357"
    "zhongzhuan-deepseek-v3.2-358"
    "zhongzhuan-deepseek-v3.2-359"
    "zhongzhuan-deepseek-v3.2-360"
    "zhongzhuan-deepseek-v3.2-361"
    "zhongzhuan-deepseek-v3.2-362"
    "zhongzhuan-deepseek-v3.2-363"
    "zhongzhuan-deepseek-v3.2-364"
    "zhongzhuan-deepseek-v3.2-365"
    "zhongzhuan-deepseek-v3.2-366"
    "zhongzhuan-deepseek-v3.2-367"
    "zhongzhuan-deepseek-v3.2-368"
    "zhongzhuan-deepseek-v3.2-369"
    "zhongzhuan-deepseek-v3.2-370"
    "zhongzhuan-deepseek-v3.2-371"
    "zhongzhuan-deepseek-v3.2-372"
    "zhongzhuan-deepseek-v3.2-373"
    "zhongzhuan-deepseek-v3.2-374"
    "zhongzhuan-deepseek-v3.2-375"
    "zhongzhuan-deepseek-v3.2-376"
    "zhongzhuan-deepseek-v3.2-377"
    "zhongzhuan-deepseek-v3.2-378"
    "zhongzhuan-deepseek-v3.2-379"
    "zhongzhuan-deepseek-v3.2-380"
    "zhongzhuan-deepseek-v3.2-381"
    "zhongzhuan-deepseek-v3.2-382"
    "zhongzhuan-deepseek-v3.2-383"
    "zhongzhuan-deepseek-v3.2-384"
    "zhongzhuan-deepseek-v3.2-385"
    "zhongzhuan-deepseek-v3.2-386"
    "zhongzhuan-deepseek-v3.2-387"
    "zhongzhuan-deepseek-v3.2-388"
    "zhongzhuan-deepseek-v3.2-389"
    "zhongzhuan-deepseek-v3.2-390"
    "zhongzhuan-deepseek-v3.2-391"
    "zhongzhuan-deepseek-v3.2-392"
    "zhongzhuan-deepseek-v3.2-393"
    "zhongzhuan-deepseek-v3.2-394"
    "zhongzhuan-deepseek-v3.2-395"
    "zhongzhuan-deepseek-v3.2-396"
    "zhongzhuan-deepseek-v3.2-397"
    "zhongzhuan-deepseek-v3.2-398"
    "zhongzhuan-deepseek-v3.2-399"
    "zhongzhuan-deepseek-v3.2-400"
    "zhongzhuan-deepseek-v3.2-401"
    "zhongzhuan-deepseek-v3.2-402"
    "zhongzhuan-deepseek-v3.2-403"
    "zhongzhuan-deepseek-v3.2-404"
    "zhongzhuan-deepseek-v3.2-405"
    "zhongzhuan-deepseek-v3.2-406"
    "zhongzhuan-deepseek-v3.2-407"
    "zhongzhuan-deepseek-v3.2-408"
    "zhongzhuan-deepseek-v3.2-409"
    "zhongzhuan-deepseek-v3.2-410"
    "zhongzhuan-deepseek-v3.2-411"
    "zhongzhuan-deepseek-v3.2-412"
    "zhongzhuan-deepseek-v3.2-413"
    "zhongzhuan-deepseek-v3.2-414"
    "zhongzhuan-deepseek-v3.2-415"
    "zhongzhuan-deepseek-v3.2-416"
    "zhongzhuan-deepseek-v3.2-417"
    "zhongzhuan-deepseek-v3.2-418"
    "zhongzhuan-deepseek-v3.2-419"
    "zhongzhuan-deepseek-v3.2-420"
    "zhongzhuan-deepseek-v3.2-421"
    "zhongzhuan-deepseek-v3.2-422"
    "zhongzhuan-deepseek-v3.2-423"
    "zhongzhuan-deepseek-v3.2-424"
    "zhongzhuan-deepseek-v3.2-425"
    "zhongzhuan-deepseek-v3.2-426"
    "zhongzhuan-deepseek-v3.2-427"
    "zhongzhuan-deepseek-v3.2-428"
    "zhongzhuan-deepseek-v3.2-429"
    "zhongzhuan-deepseek-v3.2-430"
    "zhongzhuan-deepseek-v3.2-431"
    "zhongzhuan-deepseek-v3.2-432"
    "zhongzhuan-deepseek-v3.2-433"
    "zhongzhuan-deepseek-v3.2-434"
    "zhongzhuan-deepseek-v3.2-435"
    "zhongzhuan-deepseek-v3.2-436"
    "zhongzhuan-deepseek-v3.2-437"
    "zhongzhuan-deepseek-v3.2-438"
    "zhongzhuan-deepseek-v3.2-439"
    "zhongzhuan-deepseek-v3.2-440"
    "zhongzhuan-deepseek-v3.2-441"
    "zhongzhuan-deepseek-v3.2-442"
    "zhongzhuan-deepseek-v3.2-443"
    "zhongzhuan-deepseek-v3.2-444"
    "zhongzhuan-deepseek-v3.2-445"
    "zhongzhuan-deepseek-v3.2-446"
    "zhongzhuan-deepseek-v3.2-447"
    "zhongzhuan-deepseek-v3.2-448"
    "zhongzhuan-deepseek-v3.2-449"
    "zhongzhuan-deepseek-v3.2-450"
    "zhongzhuan-deepseek-v3.2-451"
    "zhongzhuan-deepseek-v3.2-452"
    "zhongzhuan-deepseek-v3.2-453"
    "zhongzhuan-deepseek-v3.2-454"
    "zhongzhuan-deepseek-v3.2-455"
    "zhongzhuan-deepseek-v3.2-456"
    "zhongzhuan-deepseek-v3.2-457"
    "zhongzhuan-deepseek-v3.2-458"
    "zhongzhuan-deepseek-v3.2-459"
    "zhongzhuan-deepseek-v3.2-460"
    "zhongzhuan-deepseek-v3.2-461"
    "zhongzhuan-deepseek-v3.2-462"
    "zhongzhuan-deepseek-v3.2-463"
    "zhongzhuan-deepseek-v3.2-464"
    "zhongzhuan-deepseek-v3.2-465"
    "zhongzhuan-deepseek-v3.2-466"
    "zhongzhuan-deepseek-v3.2-467"
    "zhongzhuan-deepseek-v3.2-468"
    "zhongzhuan-deepseek-v3.2-469"
    "zhongzhuan-deepseek-v3.2-470"
    "zhongzhuan-deepseek-v3.2-471"
    "zhongzhuan-deepseek-v3.2-472"
    "zhongzhuan-deepseek-v3.2-473"
    "zhongzhuan-deepseek-v3.2-474"
    "zhongzhuan-deepseek-v3.2-475"
    "zhongzhuan-deepseek-v3.2-476"
    "zhongzhuan-deepseek-v3.2-477"
    "zhongzhuan-deepseek-v3.2-478"
    "zhongzhuan-deepseek-v3.2-479"
    "zhongzhuan-deepseek-v3.2-480"
    "zhongzhuan-deepseek-v3.2-481"
    "zhongzhuan-deepseek-v3.2-482"
    "zhongzhuan-deepseek-v3.2-483"
    "zhongzhuan-deepseek-v3.2-484"
    "zhongzhuan-deepseek-v3.2-485"
    "zhongzhuan-deepseek-v3.2-486"
    "zhongzhuan-deepseek-v3.2-487"
    "zhongzhuan-deepseek-v3.2-488"
    "zhongzhuan-deepseek-v3.2-489"
    "zhongzhuan-deepseek-v3.2-490"
    "zhongzhuan-deepseek-v3.2-491"
    "zhongzhuan-deepseek-v3.2-492"
    "zhongzhuan-deepseek-v3.2-493"
    "zhongzhuan-deepseek-v3.2-494"
    "zhongzhuan-deepseek-v3.2-495"
    "zhongzhuan-deepseek-v3.2-496"
    "zhongzhuan-deepseek-v3.2-497"
    "zhongzhuan-deepseek-v3.2-498"
    "zhongzhuan-deepseek-v3.2-499"
    "zhongzhuan-deepseek-v3.2-500"
)

# Per-stage API key pools. By default every v2 LLM stage reuses the same
# 500-key session pool. Override one array here if a stage should use a
# smaller/different pool.
GT_CLUSTER_API_KEYS=("${SESSION_API_KEYS[@]}")
AGENT_EXTRACT_API_KEYS=("${SESSION_API_KEYS[@]}")
REASONING_STEP_API_KEYS=("${SESSION_API_KEYS[@]}")
CLUSTER_COMPARE_API_KEYS=("${SESSION_API_KEYS[@]}")

# ======================================================================
# Shared LLM pool parameters, same defaults as run_benchmark.sh
# ======================================================================
# LLM_POOL_MODE=1 enables request-level API-key pooling for supported v2
# stages. Set to 0 only for single-key/debug runs.
LLM_POOL_MODE="${LLM_POOL_MODE:-1}"
# LLM_POOL_TASK_MAX_ATTEMPTS: total attempts per case/task across the pool.
LLM_POOL_TASK_MAX_ATTEMPTS="${LLM_POOL_TASK_MAX_ATTEMPTS:-5}"
# LLM_POOL_RETRY_COOLDOWN_*: backoff range after rate-limit or transient API
# errors. Larger values are gentler on providers but slower.
LLM_POOL_RETRY_COOLDOWN_INITIAL="${LLM_POOL_RETRY_COOLDOWN_INITIAL:-10}"
LLM_POOL_RETRY_COOLDOWN_MAX="${LLM_POOL_RETRY_COOLDOWN_MAX:-60}"
# LLM_POOL_REQUEST_INTERVAL: minimum seconds between requests per worker/key.
LLM_POOL_REQUEST_INTERVAL="${LLM_POOL_REQUEST_INTERVAL:-0.5}"
# LLM_POOL_PROGRESS_INTERVAL: seconds between pool progress log updates.
LLM_POOL_PROGRESS_INTERVAL="${LLM_POOL_PROGRESS_INTERVAL:-10}"

# ======================================================================
# v2 GT cluster extraction parameters.
# These affect semantic GT extraction only: clinical evidence clusters,
# GT desires, and GT intentions. Formula calculation remains deterministic.
# ======================================================================
GT_CLUSTER_TEMPERATURE="${GT_CLUSTER_TEMPERATURE:-0.0}"
GT_CLUSTER_MAX_OUTPUT_TOKENS="${GT_CLUSTER_MAX_OUTPUT_TOKENS:-8000}"
# GT_CLUSTER_MAX_OUTPUT_TOKENS_CAP: adaptive retry ceiling. If the API stops
# because of output length or returns truncated JSON, v2 retries with a larger
# budget up to this cap.
GT_CLUSTER_MAX_OUTPUT_TOKENS_CAP="${GT_CLUSTER_MAX_OUTPUT_TOKENS_CAP:-16000}"
GT_CLUSTER_REQUEST_INTERVAL="${GT_CLUSTER_REQUEST_INTERVAL:-0.5}"
GT_CLUSTER_MAX_RETRIES="${GT_CLUSTER_MAX_RETRIES:-20}"
GT_CLUSTER_RETRY_COOLDOWN_INITIAL="${GT_CLUSTER_RETRY_COOLDOWN_INITIAL:-30}"
GT_CLUSTER_RETRY_COOLDOWN_MAX="${GT_CLUSTER_RETRY_COOLDOWN_MAX:-300}"

# v2 agent reasoning-step extraction parameters.
# This stage reads already-extracted agent traces and asks the LLM to split
# long turns into reasoning_steps with desires, intention labels, and handled
# clusters. It does not modify the original multi-agent prompt/output.
REASONING_STEP_TEMPERATURE="${REASONING_STEP_TEMPERATURE:-0.0}"
REASONING_STEP_MAX_OUTPUT_TOKENS="${REASONING_STEP_MAX_OUTPUT_TOKENS:-4000}"
# REASONING_STEP_MAX_OUTPUT_TOKENS_CAP: adaptive retry ceiling for long
# multi-agent turns that produce truncated reasoning-step JSON.
REASONING_STEP_MAX_OUTPUT_TOKENS_CAP="${REASONING_STEP_MAX_OUTPUT_TOKENS_CAP:-8000}"
REASONING_STEP_REQUEST_INTERVAL="${REASONING_STEP_REQUEST_INTERVAL:-0.5}"
REASONING_STEP_MAX_RETRIES="${REASONING_STEP_MAX_RETRIES:-20}"
REASONING_STEP_RETRY_COOLDOWN_INITIAL="${REASONING_STEP_RETRY_COOLDOWN_INITIAL:-30}"
REASONING_STEP_RETRY_COOLDOWN_MAX="${REASONING_STEP_RETRY_COOLDOWN_MAX:-300}"

# v2 semantic comparison judge parameters.
# The judge handles cluster matching, desire matching, soft intention
# equivalence, and semantic diagnosis equivalence. Numeric metrics are still
# computed by rules after this stage.
CLUSTER_COMPARE_MODEL_TAG="${CLUSTER_COMPARE_MODEL_TAG:-zhongzhuan-deepseek-v3.2-001}"
CLUSTER_COMPARE_TEMPERATURE="${CLUSTER_COMPARE_TEMPERATURE:-0.0}"
CLUSTER_COMPARE_REQUEST_INTERVAL="${CLUSTER_COMPARE_REQUEST_INTERVAL:-0.5}"
# CLUSTER_COMPARE_API_KEYS_FILE: optional newline-delimited API config tags
# for the comparison judge. When empty, CLUSTER_COMPARE_API_KEYS is used.
CLUSTER_COMPARE_API_KEYS_FILE="${CLUSTER_COMPARE_API_KEYS_FILE:-${COMPARE_API_KEYS_FILE:-}}"

# Input routing.
# BDI_CASES_PATH is the case bank used for GT extraction.
BDI_CASES_PATH="${BDI_CASES_PATH:-$(bdi_project_root)/data/bdi_cases.jsonl}"
# INITIAL_AGENT_INPUT_DIR / FOLLOWUP_AGENT_INPUT_DIR are the raw agent output
# roots. BENCHMARK_STAGE selects one of them automatically.
INITIAL_AGENT_INPUT_DIR="${INITIAL_AGENT_INPUT_DIR:-output/MAC/inital/deepseek-chat/4-10/1}"
FOLLOWUP_AGENT_INPUT_DIR="${FOLLOWUP_AGENT_INPUT_DIR:-output/MAC/follow_up/zhongzhuan-deepseek-v3.2-001/3-13/1}"
if [ "$BENCHMARK_STAGE" = "follow_up" ]; then
    DEFAULT_AGENT_INPUT_DIR="$FOLLOWUP_AGENT_INPUT_DIR"
elif [ "$BENCHMARK_STAGE" = "inital" ]; then
    DEFAULT_AGENT_INPUT_DIR="$INITIAL_AGENT_INPUT_DIR"
else
    echo "Unsupported BENCHMARK_STAGE: $BENCHMARK_STAGE" >&2
    exit 1
fi
# AGENT_INPUT_DIR overrides the automatic stage-based agent source selection.
# Use it when evaluating a different model/run while keeping the same stage.
AGENT_INPUT_DIR="${AGENT_INPUT_DIR:-$DEFAULT_AGENT_INPUT_DIR}"
# AGENT_TRACES_PATH is the lightweight v2 conversation trace used by reasoning
# step extraction, comparison, and metrics. It is built directly from raw
# *_conversation.json files and does not apply v1 atomic belief count limits.
AGENT_TRACES_PATH="${AGENT_TRACES_PATH:-${RUN_ROOT:-}/agent_conversation_trace/agent_conversation_traces.jsonl}"

export RUN_MODE SPLIT_NAME MONITOR_INTERVAL BDI_LLM_LOG_RETRIES

STAGE_ORDER=(gt_cluster_extract agent_conversation_trace reasoning_step_extract cluster_compare cluster_metrics)

_join_tags() {
    local IFS=,
    echo "$*"
}

apply_case_limit() {
    if [ "${CASE_LIMIT:-0}" -le 0 ]; then
        return 0
    fi
    local limited_case_ids_file="${RUN_ROOT}/manifest/${SPLIT_NAME}_case_ids.limit_${CASE_LIMIT}.txt"
    head -n "$CASE_LIMIT" "$CASE_IDS_FILE" > "$limited_case_ids_file"
    CASE_IDS_FILE="$limited_case_ids_file"
    export CASE_IDS_FILE
}

run_gt_cluster_extract() {
    local output_dir="${RUN_ROOT}/gt_cluster_extract"
    local summary_path="${RUN_ROOT}/manifest/gt_cluster_extract_summary.json"
    local main_log="${RUN_ROOT}/logs/gt_cluster_extract.log"
    mkdir -p "$output_dir"
    : > "$main_log"

    local model_tag="${GT_CLUSTER_API_KEYS[0]}"
    local gt_cluster_keys_str
    gt_cluster_keys_str="$(_join_tags "${GT_CLUSTER_API_KEYS[@]}")"

    bdi_run_stage \
        "gt_cluster_extract" \
        "$output_dir" \
        "$summary_path" \
        env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="gt_cluster_extract" SUMMARY_PATH="$summary_path" \
            LOG_PATH="$main_log" STATUS_PATH="${RUN_ROOT}/status/gt_cluster_extract.json" SPLIT_NAME="$SPLIT_NAME" \
            CASE_IDS_FILE="$CASE_IDS_FILE" MODEL_TAG="$model_tag" BDI_CASES_PATH="$BDI_CASES_PATH" \
            OUTPUT_PATH="${output_dir}/gt_clusters.jsonl" CONFIG_LIST_PATH="$(bdi_project_root)/configs/config_list.json" \
            STAGE_FILTER="$BENCHMARK_STAGE" \
            LLM_POOL_MODE="$LLM_POOL_MODE" LLM_POOL_KEY_TAGS_STR="$gt_cluster_keys_str" \
            POOL_CHECKPOINT="${output_dir}/gt_cluster_pool_tasks.jsonl" POOL_LOG_PATH="$main_log" SUMMARY_PATH="$summary_path" \
            POOL_TASK_MAX_ATTEMPTS="$LLM_POOL_TASK_MAX_ATTEMPTS" \
            POOL_RETRY_COOLDOWN_INITIAL="$LLM_POOL_RETRY_COOLDOWN_INITIAL" \
            POOL_RETRY_COOLDOWN_MAX="$LLM_POOL_RETRY_COOLDOWN_MAX" \
            POOL_REQUEST_INTERVAL="$LLM_POOL_REQUEST_INTERVAL" \
            POOL_PROGRESS_INTERVAL="$LLM_POOL_PROGRESS_INTERVAL" \
            TEMPERATURE="$GT_CLUSTER_TEMPERATURE" MAX_OUTPUT_TOKENS="$GT_CLUSTER_MAX_OUTPUT_TOKENS" \
            MAX_OUTPUT_TOKENS_CAP="$GT_CLUSTER_MAX_OUTPUT_TOKENS_CAP" \
            REQUEST_INTERVAL="$GT_CLUSTER_REQUEST_INTERVAL" MAX_RETRIES="$GT_CLUSTER_MAX_RETRIES" \
            RETRY_COOLDOWN_INITIAL="$GT_CLUSTER_RETRY_COOLDOWN_INITIAL" \
            RETRY_COOLDOWN_MAX="$GT_CLUSTER_RETRY_COOLDOWN_MAX" \
            bash "${SCRIPT_DIR}/extract_gt_clusters.sh"
}

run_agent_conversation_trace() {
    local output_dir="${RUN_ROOT}/agent_conversation_trace"
    local summary_path="${RUN_ROOT}/manifest/agent_conversation_trace_summary.json"
    local main_log="${RUN_ROOT}/logs/agent_conversation_trace.log"
    mkdir -p "$output_dir"
    : > "$main_log"

    bdi_run_stage \
        "agent_conversation_trace" \
        "$output_dir" \
        "$summary_path" \
        env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="agent_conversation_trace" SUMMARY_PATH="$summary_path" \
            LOG_PATH="$main_log" STATUS_PATH="${RUN_ROOT}/status/agent_conversation_trace.json" SPLIT_NAME="$SPLIT_NAME" \
            CASE_IDS_FILE="$CASE_IDS_FILE" INPUT_DIR="$AGENT_INPUT_DIR" BDI_CASES_PATH="$BDI_CASES_PATH" \
            OUTPUT_PATH="${output_dir}/agent_conversation_traces.jsonl" STAGE_FILTER="$BENCHMARK_STAGE" \
            bash "${SCRIPT_DIR}/build_agent_conversation_traces.sh"
}

run_reasoning_step_extract() {
    local output_dir="${RUN_ROOT}/reasoning_step_extract"
    local summary_path="${RUN_ROOT}/manifest/reasoning_step_extract_summary.json"
    local main_log="${RUN_ROOT}/logs/reasoning_step_extract.log"
    mkdir -p "$output_dir"
    : > "$main_log"

    local model_tag="${REASONING_STEP_API_KEYS[0]}"
    local reasoning_step_keys_str
    reasoning_step_keys_str="$(_join_tags "${REASONING_STEP_API_KEYS[@]}")"

    bdi_run_stage \
        "reasoning_step_extract" \
        "$output_dir" \
        "$summary_path" \
        env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="reasoning_step_extract" SUMMARY_PATH="$summary_path" \
            LOG_PATH="$main_log" STATUS_PATH="${RUN_ROOT}/status/reasoning_step_extract.json" SPLIT_NAME="$SPLIT_NAME" \
            CASE_IDS_FILE="$CASE_IDS_FILE" MODEL_TAG="$model_tag" AGENT_TRACES_PATH="${RUN_ROOT}/agent_conversation_trace/agent_conversation_traces.jsonl" \
            GT_CLUSTER_PATH="${RUN_ROOT}/gt_cluster_extract/gt_clusters.jsonl" \
            OUTPUT_PATH="${output_dir}/reasoning_steps.jsonl" CONFIG_LIST_PATH="$(bdi_project_root)/configs/config_list.json" \
            LLM_POOL_MODE="$LLM_POOL_MODE" LLM_POOL_KEY_TAGS_STR="$reasoning_step_keys_str" \
            POOL_CHECKPOINT="${output_dir}/reasoning_step_pool_tasks.jsonl" POOL_LOG_PATH="$main_log" SUMMARY_PATH="$summary_path" \
            POOL_TASK_MAX_ATTEMPTS="$LLM_POOL_TASK_MAX_ATTEMPTS" \
            POOL_RETRY_COOLDOWN_INITIAL="$LLM_POOL_RETRY_COOLDOWN_INITIAL" \
            POOL_RETRY_COOLDOWN_MAX="$LLM_POOL_RETRY_COOLDOWN_MAX" \
            POOL_REQUEST_INTERVAL="$LLM_POOL_REQUEST_INTERVAL" \
            POOL_PROGRESS_INTERVAL="$LLM_POOL_PROGRESS_INTERVAL" \
            TEMPERATURE="$REASONING_STEP_TEMPERATURE" MAX_OUTPUT_TOKENS="$REASONING_STEP_MAX_OUTPUT_TOKENS" \
            MAX_OUTPUT_TOKENS_CAP="$REASONING_STEP_MAX_OUTPUT_TOKENS_CAP" \
            REQUEST_INTERVAL="$REASONING_STEP_REQUEST_INTERVAL" MAX_RETRIES="$REASONING_STEP_MAX_RETRIES" \
            RETRY_COOLDOWN_INITIAL="$REASONING_STEP_RETRY_COOLDOWN_INITIAL" \
            RETRY_COOLDOWN_MAX="$REASONING_STEP_RETRY_COOLDOWN_MAX" \
            bash "${SCRIPT_DIR}/extract_agent_reasoning_steps.sh"
}

run_cluster_compare() {
    local output_dir="${RUN_ROOT}/cluster_compare"
    local summary_path="${RUN_ROOT}/manifest/cluster_compare_summary.json"
    local main_log="${RUN_ROOT}/logs/cluster_compare.log"
    mkdir -p "$output_dir"
    : > "$main_log"

    local model_tag="$CLUSTER_COMPARE_MODEL_TAG"
    local cluster_compare_keys_str
    cluster_compare_keys_str="$(_join_tags "${CLUSTER_COMPARE_API_KEYS[@]}")"

    bdi_run_stage \
        "cluster_compare" \
        "$output_dir" \
        "$summary_path" \
        env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="cluster_compare" SUMMARY_PATH="$summary_path" \
            LOG_PATH="$main_log" STATUS_PATH="${RUN_ROOT}/status/cluster_compare.json" SPLIT_NAME="$SPLIT_NAME" \
            CASE_IDS_FILE="$CASE_IDS_FILE" MODEL_TAG="$model_tag" \
            GT_CLUSTER_PATH="${RUN_ROOT}/gt_cluster_extract/gt_clusters.jsonl" \
            REASONING_STEPS_PATH="${RUN_ROOT}/reasoning_step_extract/reasoning_steps.jsonl" \
            AGENT_TRACES_PATH="${RUN_ROOT}/agent_conversation_trace/agent_conversation_traces.jsonl" OUTPUT_PATH="${output_dir}/cluster_comparison.jsonl" \
            CONFIG_LIST_PATH="$(bdi_project_root)/configs/config_list.json" \
            TEMPERATURE="$CLUSTER_COMPARE_TEMPERATURE" REQUEST_INTERVAL="$CLUSTER_COMPARE_REQUEST_INTERVAL" \
            LLM_POOL_MODE="$LLM_POOL_MODE" LLM_POOL_KEY_TAGS_STR="$cluster_compare_keys_str" KEY_FILE_PATH="$CLUSTER_COMPARE_API_KEYS_FILE" \
            POOL_CHECKPOINT="${output_dir}/cluster_compare_pool_tasks.jsonl" POOL_LOG_PATH="$main_log" SUMMARY_PATH="$summary_path" \
            POOL_TASK_MAX_ATTEMPTS="$LLM_POOL_TASK_MAX_ATTEMPTS" \
            POOL_RETRY_COOLDOWN_INITIAL="$LLM_POOL_RETRY_COOLDOWN_INITIAL" \
            POOL_RETRY_COOLDOWN_MAX="$LLM_POOL_RETRY_COOLDOWN_MAX" \
            POOL_REQUEST_INTERVAL="$LLM_POOL_REQUEST_INTERVAL" \
            POOL_PROGRESS_INTERVAL="$LLM_POOL_PROGRESS_INTERVAL" \
            bash "${SCRIPT_DIR}/compare_clusters.sh"
}

run_cluster_metrics() {
    local output_dir="${RUN_ROOT}/cluster_metrics"
    local summary_path="${RUN_ROOT}/manifest/cluster_metrics_stage_summary.json"
    local main_log="${RUN_ROOT}/logs/cluster_metrics.log"
    mkdir -p "$output_dir"
    : > "$main_log"

    bdi_run_stage \
        "cluster_metrics" \
        "$output_dir" \
        "$summary_path" \
        env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="cluster_metrics" SUMMARY_PATH="$summary_path" \
            LOG_PATH="$main_log" STATUS_PATH="${RUN_ROOT}/status/cluster_metrics.json" SPLIT_NAME="$SPLIT_NAME" \
            CASE_IDS_FILE="$CASE_IDS_FILE" \
            CLUSTER_COMPARISON_PATH="${RUN_ROOT}/cluster_compare/cluster_comparison.jsonl" \
            REASONING_STEPS_PATH="${RUN_ROOT}/reasoning_step_extract/reasoning_steps.jsonl" \
            AGENT_TRACES_PATH="${RUN_ROOT}/agent_conversation_trace/agent_conversation_traces.jsonl" \
            CASE_OUTPUT_PATH="${output_dir}/cluster_metrics_case.jsonl" \
            SUMMARY_OUTPUT_PATH="${output_dir}/cluster_metrics_summary.json" \
            bash "${SCRIPT_DIR}/eval_cluster_metrics.sh"
}

bdi_init_run_context "$RUN_MODE" "$SPLIT_NAME"
bdi_prepare_case_ids "$SPLIT_NAME" "${RUN_ROOT}/manifest/${SPLIT_NAME}_case_ids.txt"
apply_case_limit

echo "=========================================="
echo "BDI Benchmark v2"
echo "=========================================="
echo "Run ID:             $RUN_ID"
echo "Run Root:           $RUN_ROOT"
echo "Split:              $SPLIT_NAME"
echo "Case Limit:         $CASE_LIMIT"
echo "Benchmark Stage:    $BENCHMARK_STAGE"
echo "Case IDs File:      $CASE_IDS_FILE"
echo "Agent Input Dir:    $AGENT_INPUT_DIR"
echo "LLM Pool Mode:      $LLM_POOL_MODE"
echo "GT Cluster Workers: ${#GT_CLUSTER_API_KEYS[@]}"
echo "Step Workers:       ${#REASONING_STEP_API_KEYS[@]}"
echo "Compare Workers:    ${#CLUSTER_COMPARE_API_KEYS[@]}"
echo "=========================================="

run_gt_cluster_extract
run_agent_conversation_trace
run_reasoning_step_extract
run_cluster_compare
run_cluster_metrics

bdi_render_progress
echo ""
echo "=========================================="
echo "BDI Benchmark v2 complete"
echo "Run root:             $RUN_ROOT"
echo "GT clusters:          $RUN_ROOT/gt_cluster_extract/gt_clusters.jsonl"
echo "Agent traces:         $RUN_ROOT/agent_conversation_trace/agent_conversation_traces.jsonl"
echo "Reasoning steps:      $RUN_ROOT/reasoning_step_extract/reasoning_steps.jsonl"
echo "Cluster comparison:   $RUN_ROOT/cluster_compare/cluster_comparison.jsonl"
echo "Cluster metrics:      $RUN_ROOT/cluster_metrics/cluster_metrics_summary.json"
echo "=========================================="
