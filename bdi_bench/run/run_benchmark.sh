#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

# ======================================================================
# ★ 配置区 - 日常只改这里 ★
# ======================================================================
#
# 这是完整外循环入口：
#   gt_extract -> gt_proxy -> repeatability -> agent_extract -> agent_proxy -> compare -> metrics -> benchmark_summary
#
# 你调参时建议按这个顺序看：
#   1) SPLIT_NAME / session 并行 key
#   2) GT extract / agent extract
#   3) agent semantic judge / compare
#   4) baseline / significance / anti-gaming
# ======================================================================
RUN_MODE="full"
# SPLIT_NAME:
# - confirmatory: 默认更大规模/正式验证
# - pilot / dev: 适合先做小规模实验
# - 这里同步你当前 GT/Agent 内循环的默认值为 pilot。
# - 如果你要正式全量实验，执行前请手动改回 confirmatory。
SPLIT_NAME="${SPLIT_NAME:-confirmatory}"
# MONITOR_INTERVAL:
# - 终端面板刷新间隔，单位秒
# - 同步 run_gt_proxy.sh / run_agent_proxy.sh 当前默认值
MONITOR_INTERVAL="${MONITOR_INTERVAL:-10}"
# BDI_LLM_LOG_RETRIES:
# - 0 = benchmark 终端只保留外层进度面板，不打印 LLM 内部 retry 细节
# - 如需排查单次 API 重试，可临时设为 1；错误类型仍会进入任务 checkpoint/summary
BDI_LLM_LOG_RETRIES="${BDI_LLM_LOG_RETRIES:-0}"

# SESSION_API_KEYS:
# - 当前 session 共用的一组 key
# - GT extract / agent extract / compare 默认都复用这组 key
# - 这里显式列出 zhongzhuan-deepseek-v3.2-001 到 400，不使用 for 自动生成
# - 你日常只改这一组即可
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
)
GT_EXTRACT_API_KEYS=("${SESSION_API_KEYS[@]}")
AGENT_EXTRACT_API_KEYS=("${SESSION_API_KEYS[@]}")
COMPARE_API_KEYS=("${SESSION_API_KEYS[@]}")

# ======================================================================
# 统一 LLM 请求池参数
# ======================================================================

# LLM_POOL_MODE:
# - 1: 默认使用请求级 key 池，所有 SESSION_API_KEYS 都作为活跃 worker
# - 0: 回退到旧的按 batch 绑定 key 的外层并发模式
LLM_POOL_MODE="${LLM_POOL_MODE:-1}"
# LLM_POOL_TASK_MAX_ATTEMPTS:
# - 单个 LLM 任务最多尝试次数；失败后由池统一 cooldown 和重试
# - 默认 5 次，和 extract/compare 工具的默认值保持一致
LLM_POOL_TASK_MAX_ATTEMPTS="${LLM_POOL_TASK_MAX_ATTEMPTS:-5}"
# LLM_POOL_RETRY_COOLDOWN_INITIAL / MAX:
# - 池级失败任务冷却秒数；连续失败指数退避，最高不超过 max
LLM_POOL_RETRY_COOLDOWN_INITIAL="${LLM_POOL_RETRY_COOLDOWN_INITIAL:-10}"
LLM_POOL_RETRY_COOLDOWN_MAX="${LLM_POOL_RETRY_COOLDOWN_MAX:-60}"
# LLM_POOL_REQUEST_INTERVAL:
# - 每个 key worker 两次请求之间的最小间隔，单位秒
LLM_POOL_REQUEST_INTERVAL="${LLM_POOL_REQUEST_INTERVAL:-0.5}"
# LLM_POOL_PROGRESS_INTERVAL:
# - pool 进度日志刷新间隔，单位秒
LLM_POOL_PROGRESS_INTERVAL="${LLM_POOL_PROGRESS_INTERVAL:-10}"

# ======================================================================
# GT extract 参数
# ======================================================================

# GT_MAX_BELIEFS:
# - GT 每个 case 最多保留多少条 belief
# - 同步 run_gt_proxy.sh 当前默认值
GT_MAX_BELIEFS="${GT_MAX_BELIEFS:-30}"
# GT_TEMPERATURE:
# - GT 提取温度，通常越低越稳定
# - 同步 run_gt_proxy.sh 当前默认值
GT_TEMPERATURE="${GT_TEMPERATURE:-0.1}"
# GT_EXTRACT_REQUEST_INTERVAL:
# - GT extract 每个 worker 自己的 API 间隔，单位秒
# - 同步 run_gt_proxy.sh 当前默认值
GT_EXTRACT_REQUEST_INTERVAL="${GT_EXTRACT_REQUEST_INTERVAL:-0.5}"
# GT_MAX_OUTPUT_TOKENS:
# - GT extract 每次 LLM 调用最大输出 token 数
# - 部分 case 的 ground_truth + evidence_bank 较长，2000 可能导致 JSON 截断
# - 增大到 4000 可以显著降低 json_parse_failed 失败率
GT_MAX_OUTPUT_TOKENS="${GT_MAX_OUTPUT_TOKENS:-6000}"
# GT_MAX_RETRIES:
# - GT extract 单个 API 请求最大尝试次数
# - API 短暂失败时会自动冷却后重试，不会立刻放弃整轮流程
GT_MAX_RETRIES="${GT_MAX_RETRIES:-20}"
# GT_RETRY_COOLDOWN_INITIAL / MAX:
# - GT extract 请求失败后的冷却秒数
# - 第一次失败用 initial，连续失败会指数退避，最高不超过 max
GT_RETRY_COOLDOWN_INITIAL="${GT_RETRY_COOLDOWN_INITIAL:-30}"
GT_RETRY_COOLDOWN_MAX="${GT_RETRY_COOLDOWN_MAX:-300}"

# ======================================================================
# GT proxy / repeatability 参数
# 和 run_gt_proxy.sh 里含义一致
# ======================================================================

# SKIP_GT_PROXY:
# - 0 = 默认执行 gt_proxy
# - 1 = 跳过 gt_proxy，只保留 gt_extract 的结果继续后续流程
# - 用法示例:
#     SKIP_GT_PROXY=1 bash bdi_bench/run/run_benchmark.sh
SKIP_GT_PROXY="${SKIP_GT_PROXY:-0}"
# HARD_FAIL_POLICY:
# - gt_proxy 遇到 hard fail 时的处理策略
# - zero_score = 该 hard fail case 按 0 分处理，流程继续
HARD_FAIL_POLICY="${HARD_FAIL_POLICY:-zero_score}"
# GT_PROXY_JUDGE_MODE:
# - hybrid = 使用 LLM judge + rule fallback
# - rule_only = 不调用 LLM judge，只走规则
GT_PROXY_JUDGE_MODE="${GT_PROXY_JUDGE_MODE:-hybrid}"
# JUDGE_API_KEYS:
# - GT proxy judge 阶段专用 key；为空时复用 GT_EXTRACT_API_KEYS
JUDGE_API_KEYS=()
JUDGE_MODEL_TAG="${JUDGE_MODEL_TAG:-zhongzhuan-deepseek-v3.2-001}"
JUDGE_REQUEST_INTERVAL="${JUDGE_REQUEST_INTERVAL:-1}"
JUDGE_MAX_RETRIES="${JUDGE_MAX_RETRIES:-3}"
JUDGE_TEMPERATURE="${JUDGE_TEMPERATURE:-0.0}"

REPEAT_MODEL_TAG="${REPEAT_MODEL_TAG:-zhongzhuan-deepseek-v3.2-002}"
REPEAT_REQUEST_INTERVAL="${REPEAT_REQUEST_INTERVAL:-1}"
REPEAT_K="${REPEAT_K:-3}"
REPEAT_SAMPLE_SIZE="${REPEAT_SAMPLE_SIZE:-0}"
# SKIP_REPEAT:
# - 1 = 默认跳过 repeatability，节省时间和 token
# - 0 = 开启 repeatability
# - 用法示例:
#     SKIP_REPEAT=0 bash bdi_bench/run/run_benchmark.sh
SKIP_REPEAT="${SKIP_REPEAT:-1}"

# ======================================================================
# Agent extract 参数
# 和 run_agent_proxy.sh 里含义一致
# ======================================================================

# AGENT_INPUT_DIR:
# - 原始对话输入目录
AGENT_INPUT_DIR="${AGENT_INPUT_DIR:-output/MAC/inital/deepseek-chat/4-10/1}"
# AGENT_EXTRACT_MODE:
# - llm / rule
AGENT_EXTRACT_MODE="${AGENT_EXTRACT_MODE:-llm}"
# AGENT_EXTRACT_TEMPERATURE:
# - agent_extract 自己的 LLM temperature
# - 只影响“Agent BDI 抽取”
# - 不影响后面的 semantic judge
# - 一般建议从 0.0 / 0.1 / 0.2 这几档试
AGENT_EXTRACT_TEMPERATURE="${AGENT_EXTRACT_TEMPERATURE:-0.0}"
# AGENT_VERIFY_MODE:
# - lexical / llm
AGENT_VERIFY_MODE="${AGENT_VERIFY_MODE:-lexical}"
# AGENT_QUALITY_PROFILE:
# - 抽取 profile
AGENT_QUALITY_PROFILE="${AGENT_QUALITY_PROFILE:-eval_balanced}"
# AGENT_VERIFY_QUALITY_PROFILE:
# - verify profile
AGENT_VERIFY_QUALITY_PROFILE="${AGENT_VERIFY_QUALITY_PROFILE:-eval_balanced}"
# AGENT_MAX_BELIEFS_PER_TURN:
# - 每个 turn 最多保留多少条 belief
# - 同步 run_agent_proxy.sh 当前默认值
AGENT_MAX_BELIEFS_PER_TURN="${AGENT_MAX_BELIEFS_PER_TURN:-6}"
# AGENT_BELIEF_MIN_OVERLAP:
# - belief/evidence overlap 最低阈值
AGENT_BELIEF_MIN_OVERLAP="${AGENT_BELIEF_MIN_OVERLAP:-0.55}"
# AGENT_EVIDENCE_CONTEXT_TOP_K:
# - 抽取 prompt 注入多少条 evidence
AGENT_EVIDENCE_CONTEXT_TOP_K="${AGENT_EVIDENCE_CONTEXT_TOP_K:-12}"
# AGENT_CANDIDATE_TOP_K:
# - verify 阶段候选 evidence 数量
AGENT_CANDIDATE_TOP_K="${AGENT_CANDIDATE_TOP_K:-10}"
# AGENT_SUPPORT_TAU:
# - supported 阈值
AGENT_SUPPORT_TAU="${AGENT_SUPPORT_TAU:-0.70}"
# AGENT_PARTIAL_TAU:
# - partial 阈值
AGENT_PARTIAL_TAU="${AGENT_PARTIAL_TAU:-0.45}"
# AGENT_LINK_POLICY:
# - strict / trace
AGENT_LINK_POLICY="${AGENT_LINK_POLICY:-strict}"
# AGENT_SUPPORT_LABELS:
# - 最终保留哪些 support label
AGENT_SUPPORT_LABELS="${AGENT_SUPPORT_LABELS:-supported}"
# AGENT_REQUEST_INTERVAL:
# - agent_extract 每个 worker 自己的 API 间隔，单位秒
# - 同步 run_agent_proxy.sh 当前默认值
AGENT_REQUEST_INTERVAL="${AGENT_REQUEST_INTERVAL:-0.5}"
# AGENT_MAX_RETRIES:
# - agent_extract 最大重试次数
AGENT_MAX_RETRIES="${AGENT_MAX_RETRIES:-20}"
# AGENT_RETRY_COOLDOWN_INITIAL / MAX:
# - agent_extract 请求失败后的冷却秒数
# - 失败后会自动重试；CMD 面板/日志会显示 retry 和 cooldown 信息
AGENT_RETRY_COOLDOWN_INITIAL="${AGENT_RETRY_COOLDOWN_INITIAL:-30}"
AGENT_RETRY_COOLDOWN_MAX="${AGENT_RETRY_COOLDOWN_MAX:-300}"

# ======================================================================
# Agent proxy / semantic judge 参数
# ======================================================================

# SKIP_AGENT_PROXY:
# - 0 = 默认执行 agent_proxy
# - 1 = 跳过 agent_proxy，只保留 agent_extract 的结果继续 compare/metrics
# - 用法示例:
#     SKIP_AGENT_PROXY=1 bash bdi_bench/run/run_benchmark.sh
SKIP_AGENT_PROXY="${SKIP_AGENT_PROXY:-0}"
# ENABLE_AGENT_PROXY:
# - 1 = 在完整 benchmark 中启用 agent_proxy
# - 0 = 跳过 agent_proxy
# - 保留兼容旧配置；新配置推荐使用 SKIP_AGENT_PROXY
ENABLE_AGENT_PROXY="${ENABLE_AGENT_PROXY:-1}"
# ENABLE_AGENT_SEMANTIC_JUDGE:
# - 1 = 开启全量 LLM semantic judge
# - 0 = 只走 rule_only fallback
ENABLE_AGENT_SEMANTIC_JUDGE="${ENABLE_AGENT_SEMANTIC_JUDGE:-1}"
# AGENT_JUDGE_API_KEYS:
# - agent semantic judge 的并行 worker 列表
# - 默认复用 SESSION_API_KEYS；需要专用 judge key 时改这里
# - 如果你删成空数组，代码会复用 AGENT_EXTRACT_API_KEYS
AGENT_JUDGE_API_KEYS=("${SESSION_API_KEYS[@]}")
# AGENT_PROXY_HARD_FAIL_POLICY:
# - agent_proxy hard fail 后怎么处理
AGENT_PROXY_HARD_FAIL_POLICY="${AGENT_PROXY_HARD_FAIL_POLICY:-zero_score}"
# AGENT_PROXY_MAX_BELIEFS_PER_CASE:
# - 单个 case 在 agent_proxy 中允许的 belief 上限
AGENT_PROXY_MAX_BELIEFS_PER_CASE="${AGENT_PROXY_MAX_BELIEFS_PER_CASE:-30}"
# AGENT_JUDGE_MODEL_TAG:
# - judge 的单 worker fallback tag
AGENT_JUDGE_MODEL_TAG="${AGENT_JUDGE_MODEL_TAG:-judge-deepseek-001}"
# AGENT_JUDGE_REQUEST_INTERVAL:
# - judge 每个 worker 自己的 API 间隔，单位秒
AGENT_JUDGE_REQUEST_INTERVAL="${AGENT_JUDGE_REQUEST_INTERVAL:-60}"
# AGENT_JUDGE_MAX_RETRIES:
# - judge 最大重试次数
AGENT_JUDGE_MAX_RETRIES="${AGENT_JUDGE_MAX_RETRIES:-20}"
# AGENT_JUDGE_TEMPERATURE:
# - judge 温度，建议固定 0.0
AGENT_JUDGE_TEMPERATURE="${AGENT_JUDGE_TEMPERATURE:-0.0}"

# ======================================================================
# Compare 参数
# 这一段控制 GT-vs-Agent 对比匹配
# ======================================================================

# COMPARE_L2_THRESHOLD:
# - 兼容保留字段
# - 现在 compare 的 belief/desire semantic match 已经改成 full-volume LLM judge
# - 这个阈值不再主导最终匹配
COMPARE_L2_THRESHOLD="${COMPARE_L2_THRESHOLD:-0.6}"
# COMPARE_L3_RANGE_LOW / HIGH:
# - 兼容保留字段
# - 现在不再用它们决定是否调用 LLM
COMPARE_L3_RANGE_LOW="${COMPARE_L3_RANGE_LOW:-0.3}"
COMPARE_L3_RANGE_HIGH="${COMPARE_L3_RANGE_HIGH:-0.7}"
# COMPARE_TEMPERATURE:
# - compare semantic judge 温度
COMPARE_TEMPERATURE="${COMPARE_TEMPERATURE:-0.0}"
# COMPARE_REQUEST_INTERVAL:
# - compare 每个 worker 自己的 API 间隔
# - belief / desire semantic compare 都会消耗这里的 judge 调用
COMPARE_REQUEST_INTERVAL="${COMPARE_REQUEST_INTERVAL:-0.5}"
# COMPARE_POOL_MODE:
# - 1 = 使用全局 API key 池按 judge task 并发
# - 0 = 保留原来的按 case batch 并发
COMPARE_POOL_MODE="${COMPARE_POOL_MODE:-1}"
# COMPARE_API_KEYS_FILE:
# - pool mode 使用，每行一个 configs/config_list.json 中的 tag
COMPARE_API_KEYS_FILE="${COMPARE_API_KEYS_FILE:-}"
# COMPARE_TASK_MAX_ATTEMPTS:
# - pool mode 中单个 judge task 最大尝试次数
COMPARE_TASK_MAX_ATTEMPTS="${COMPARE_TASK_MAX_ATTEMPTS:-20}"
# COMPARE_RETRY_COOLDOWN_INITIAL / MAX:
# - pool mode 中 task 失败后的指数退避冷却秒数
COMPARE_RETRY_COOLDOWN_INITIAL="${COMPARE_RETRY_COOLDOWN_INITIAL:-30}"
COMPARE_RETRY_COOLDOWN_MAX="${COMPARE_RETRY_COOLDOWN_MAX:-300}"
# COMPARE_PROGRESS_INTERVAL:
# - pool mode CMD 面板进度输出间隔秒数
COMPARE_PROGRESS_INTERVAL="${COMPARE_PROGRESS_INTERVAL:-10}"

# ======================================================================
# Benchmark summary / baseline / anti-gaming
# ======================================================================

# BASELINE_RUN_ID:
# - 你要对比的 baseline run 编号
BASELINE_RUN_ID="${BASELINE_RUN_ID:-}"
# BASELINE_RUN_ROOT:
# - 也可以直接填 baseline run 的路径
BASELINE_RUN_ROOT="${BASELINE_RUN_ROOT:-}"
# ENABLE_SIGNIFICANCE:
# - 1 = 计算 paired significance
ENABLE_SIGNIFICANCE="${ENABLE_SIGNIFICANCE:-1}"
# ENABLE_GUARDRAIL_AUDIT:
# - 1 = 跑 anti-gaming 审计
ENABLE_GUARDRAIL_AUDIT="${ENABLE_GUARDRAIL_AUDIT:-1}"
# AUDIT_MODEL_TAG:
# - anti-gaming 审计用哪个 LLM judge
AUDIT_MODEL_TAG="${AUDIT_MODEL_TAG:-}"
# AUDIT_SAMPLE_SIZE:
# - anti-gaming 审计抽多少条新增 matched belief
AUDIT_SAMPLE_SIZE="${AUDIT_SAMPLE_SIZE:-40}"
# AUDIT_REQUEST_INTERVAL:
# - audit judge 的请求间隔，单位秒
AUDIT_REQUEST_INTERVAL="${AUDIT_REQUEST_INTERVAL:-0.5}"

export RUN_MODE SPLIT_NAME MONITOR_INTERVAL BDI_LLM_LOG_RETRIES

STAGE_ORDER=(gt_extract gt_proxy repeatability agent_extract agent_proxy compare metrics benchmark_summary)

run_parallel_gt_extract() {
    local output_dir="${RUN_ROOT}/gt_extract"
    local summary_path="${RUN_ROOT}/manifest/gt_extract_summary.json"
    local main_log="${RUN_ROOT}/logs/gt_extract.log"
    local logs_dir="${RUN_ROOT}/logs/gt_extract"
    mkdir -p "$output_dir" "$logs_dir"
    : > "$main_log"

    local worker_count="${#GT_EXTRACT_API_KEYS[@]}"
    if [ "$LLM_POOL_MODE" = "1" ]; then
        local project_root
        project_root="$(bdi_project_root)"
        local key_args=()
        for tag in "${GT_EXTRACT_API_KEYS[@]}"; do
            key_args+=(--key-tag "$tag")
        done
        bdi_set_stage_status "gt_extract" "RUNNING" "$output_dir" "$summary_path" "$main_log" "pool workers=${worker_count}"
        echo "GT extract pool mode"
        echo "Pool workers: ${worker_count}"
        echo "Request interval: ${LLM_POOL_REQUEST_INTERVAL}s"
        echo "Task max attempts: ${LLM_POOL_TASK_MAX_ATTEMPTS}"
        echo "Retry cooldown: ${LLM_POOL_RETRY_COOLDOWN_INITIAL}s -> ${LLM_POOL_RETRY_COOLDOWN_MAX}s"
        set +e
        python3 -m bdi_bench.gt_extract_pool \
            --bdi-cases-path "${project_root}/data/bdi_cases.jsonl" \
            --output-path "${output_dir}/gt_bdi.jsonl" \
            --checkpoint-path "${output_dir}/gt_extract_tasks.jsonl" \
            --config-list-path "${project_root}/configs/config_list.json" \
            "${key_args[@]}" \
            --summary-path "$summary_path" \
            --log-path "$main_log" \
            --case-ids-file "$CASE_IDS_FILE" \
            --max-beliefs "$GT_MAX_BELIEFS" \
            --temperature "$GT_TEMPERATURE" \
            --max-output-tokens "$GT_MAX_OUTPUT_TOKENS" \
            --request-interval "$LLM_POOL_REQUEST_INTERVAL" \
            --task-max-attempts "$LLM_POOL_TASK_MAX_ATTEMPTS" \
            --retry-cooldown-initial "$LLM_POOL_RETRY_COOLDOWN_INITIAL" \
            --retry-cooldown-max "$LLM_POOL_RETRY_COOLDOWN_MAX" \
            --progress-interval "$LLM_POOL_PROGRESS_INTERVAL" \
            >>"$main_log" 2>&1 &
        local pid=$!
        while kill -0 "$pid" 2>/dev/null; do
            bdi_render_progress
            echo ""
            echo "Current log: $main_log"
            sleep "$MONITOR_INTERVAL"
        done
        wait "$pid"
        local exit_code=$?
        set -e
        if [ "$exit_code" -eq 0 ]; then
            bdi_set_stage_status "gt_extract" "SUCCESS" "$output_dir" "$summary_path" "$main_log" "pool workers=${worker_count}"
        else
            bdi_set_stage_status "gt_extract" "FAILED" "$output_dir" "$summary_path" "$main_log" "pool workers=${worker_count}"
        fi
        bdi_render_progress
        echo ""
        echo "Stage log: $main_log"
        return "$exit_code"
    fi

    if [ "$worker_count" -le 1 ]; then
        local model_tag="${GT_EXTRACT_API_KEYS[0]}"
        bdi_run_stage \
            "gt_extract" \
            "$output_dir" \
            "$summary_path" \
            env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="gt_extract" SUMMARY_PATH="$summary_path" \
                LOG_PATH="$main_log" STATUS_PATH="${RUN_ROOT}/status/gt_extract.json" SPLIT_NAME="$SPLIT_NAME" \
                CASE_IDS_FILE="$CASE_IDS_FILE" MODEL_TAG="$model_tag" MAX_BELIEFS="$GT_MAX_BELIEFS" \
                TEMPERATURE="$GT_TEMPERATURE" REQUEST_INTERVAL="$GT_EXTRACT_REQUEST_INTERVAL" \
                MAX_RETRIES="$GT_MAX_RETRIES" RETRY_COOLDOWN_INITIAL="$GT_RETRY_COOLDOWN_INITIAL" \
                RETRY_COOLDOWN_MAX="$GT_RETRY_COOLDOWN_MAX" \
                bash "${SCRIPT_DIR}/extract_gt_bdi.sh"
        return
    fi

    local total_gt_rows
    total_gt_rows="$(bdi_count_gt_stage_rows "$CASE_IDS_FILE")"
    local batch_size=$(( (total_gt_rows + worker_count - 1) / worker_count ))
    local effective_worker_count="$worker_count"
    if [ "$total_gt_rows" -lt "$effective_worker_count" ]; then
        effective_worker_count="$total_gt_rows"
    fi
    bdi_set_stage_status "gt_extract" "RUNNING" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"
    echo "GT extract parallel workers=${effective_worker_count}" >> "$main_log"

    local pids=()
    local exit_codes=()
    local i=0
    for i in "${!GT_EXTRACT_API_KEYS[@]}"; do
        local batch_id=$((i + 1))
        local tag="${GT_EXTRACT_API_KEYS[$i]}"
        local batch_start=$(( i * batch_size ))
        local this_batch_size="$batch_size"
        if [ "$batch_start" -ge "$total_gt_rows" ]; then
            continue
        fi
        if [ $(( batch_start + this_batch_size )) -gt "$total_gt_rows" ]; then
            this_batch_size=$(( total_gt_rows - batch_start ))
        fi
        local batch_log="${logs_dir}/batch_${batch_id}.log"
        local batch_summary="${output_dir}/batch_${batch_id}/extract_summary.json"
        env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="gt_extract" SUMMARY_PATH="$batch_summary" \
            LOG_PATH="$batch_log" STATUS_PATH="${RUN_ROOT}/status/gt_extract.json" SPLIT_NAME="$SPLIT_NAME" \
            CASE_IDS_FILE="$CASE_IDS_FILE" MODEL_TAG="$tag" MAX_BELIEFS="$GT_MAX_BELIEFS" \
            TEMPERATURE="$GT_TEMPERATURE" REQUEST_INTERVAL="$GT_EXTRACT_REQUEST_INTERVAL" \
            MAX_RETRIES="$GT_MAX_RETRIES" RETRY_COOLDOWN_INITIAL="$GT_RETRY_COOLDOWN_INITIAL" \
            RETRY_COOLDOWN_MAX="$GT_RETRY_COOLDOWN_MAX" \
            BATCH_ID="$batch_id" BATCH_START="$batch_start" BATCH_SIZE="$this_batch_size" \
            bash "${SCRIPT_DIR}/extract_gt_bdi.sh" >"$batch_log" 2>&1 &
        pids+=("$!")
    done
    local remaining="${#pids[@]}"
    while [ "$remaining" -gt 0 ]; do
        remaining=0
        for i in "${!pids[@]}"; do
            if kill -0 "${pids[$i]}" 2>/dev/null; then
                remaining=$((remaining + 1))
            elif [ -z "${exit_codes[$i]:-}" ]; then
                if wait "${pids[$i]}"; then exit_codes[$i]=0; else exit_codes[$i]=$?; fi
            fi
        done
        bdi_render_progress
        echo ""
        echo "GT extract parallel logs: $logs_dir"
        [ "$remaining" -gt 0 ] && sleep "$MONITOR_INTERVAL"
    done
    local failed=0
    for i in "${!exit_codes[@]}"; do
        [ "${exit_codes[$i]}" -ne 0 ] && failed=1
    done
    [ "$failed" -ne 0 ] && { bdi_set_stage_status "gt_extract" "FAILED" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"; return 1; }
    bdi_merge_stage_results "gt_bdi" "$output_dir" "${output_dir}/gt_bdi.jsonl"
    bdi_write_json_summary "$summary_path" "$(python3 - <<'PY' "$output_dir" "$effective_worker_count" "$total_gt_rows"
import json, sys
from pathlib import Path
merged = Path(sys.argv[1]) / 'gt_bdi.jsonl'
rows = sum(1 for _ in merged.open('r', encoding='utf-8')) if merged.exists() else 0
print(json.dumps({'stage':'gt_extract','mode':'parallel','worker_count':int(sys.argv[2]),'selected_rows':int(sys.argv[3]),'merged_output_path':str(merged),'merged_rows':rows}))
PY
)"
    bdi_set_stage_status "gt_extract" "SUCCESS" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"
}

run_parallel_gt_proxy() {
    local output_dir="${RUN_ROOT}/gt_proxy"
    local summary_path="${RUN_ROOT}/gt_proxy/quality_summary.json"
    local main_log="${RUN_ROOT}/logs/gt_proxy.log"
    local logs_dir="${RUN_ROOT}/logs/gt_proxy"
    local judge_batches_dir="${output_dir}/judge_batches"
    mkdir -p "$output_dir" "$logs_dir" "$judge_batches_dir"
    : > "$main_log"

    if [ "$SKIP_GT_PROXY" = "1" ]; then
        bdi_skip_stage "gt_proxy" "$output_dir" "$summary_path"
        return
    fi

    local judge_keys=()
    if [ "${#JUDGE_API_KEYS[@]}" -gt 0 ]; then
        judge_keys=("${JUDGE_API_KEYS[@]}")
    else
        judge_keys=("${GT_EXTRACT_API_KEYS[@]}")
    fi

    local worker_count="${#judge_keys[@]}"
    if [ "$LLM_POOL_MODE" = "1" ] && [ "$GT_PROXY_JUDGE_MODE" = "hybrid" ]; then
        local project_root
        project_root="$(bdi_project_root)"
        local key_args=()
        for tag in "${judge_keys[@]}"; do
            key_args+=(--key_tag "$tag")
        done
        bdi_set_stage_status "gt_proxy" "RUNNING" "$output_dir" "$summary_path" "$main_log" "pool workers=${worker_count}"
        {
            echo "GT proxy pool mode"
            echo "Pool workers: ${worker_count}"
            echo "Request interval: ${LLM_POOL_REQUEST_INTERVAL}s"
            echo "Task max attempts: ${LLM_POOL_TASK_MAX_ATTEMPTS}"
            echo "Retry cooldown: ${LLM_POOL_RETRY_COOLDOWN_INITIAL}s -> ${LLM_POOL_RETRY_COOLDOWN_MAX}s"
        } >> "$main_log"
        set +e
        python3 -m bdi_bench.gt_quality_eval \
            --bdi_cases "${project_root}/data/bdi_cases.jsonl" \
            --gt_bdi "${RUN_ROOT}/gt_extract/gt_bdi.jsonl" \
            --hard_checks_output "${output_dir}/hard_checks.jsonl" \
            --case_output "${output_dir}/quality_case.jsonl" \
            --summary_output "$summary_path" \
            --hard_fail_policy "$HARD_FAIL_POLICY" \
            --judge_mode "$GT_PROXY_JUDGE_MODE" \
            --config_list_path "${project_root}/configs/config_list.json" \
            --judge_temperature "$JUDGE_TEMPERATURE" \
            --max_beliefs "$GT_MAX_BELIEFS" \
            --case_ids_file "$CASE_IDS_FILE" \
            --pool_mode \
            "${key_args[@]}" \
            --checkpoint_path "${output_dir}/judge_tasks.jsonl" \
            --pool_task_max_attempts "$LLM_POOL_TASK_MAX_ATTEMPTS" \
            --pool_retry_cooldown_initial "$LLM_POOL_RETRY_COOLDOWN_INITIAL" \
            --pool_retry_cooldown_max "$LLM_POOL_RETRY_COOLDOWN_MAX" \
            --pool_request_interval "$LLM_POOL_REQUEST_INTERVAL" \
            --pool_progress_interval "$LLM_POOL_PROGRESS_INTERVAL" \
            --pool_log_path "$main_log" \
            >>"$main_log" 2>&1 &
        local pid=$!
        while kill -0 "$pid" 2>/dev/null; do
            bdi_render_progress
            echo ""
            echo "Current log: $main_log"
            sleep "$MONITOR_INTERVAL"
        done
        wait "$pid"
        local exit_code=$?
        set -e
        if [ "$exit_code" -eq 0 ]; then
            bdi_set_stage_status "gt_proxy" "SUCCESS" "$output_dir" "$summary_path" "$main_log" "pool workers=${worker_count}"
        else
            bdi_set_stage_status "gt_proxy" "FAILED" "$output_dir" "$summary_path" "$main_log" "pool workers=${worker_count}"
        fi
        bdi_render_progress
        echo ""
        echo "Stage log: $main_log"
        return "$exit_code"
    fi

    if [ "$GT_PROXY_JUDGE_MODE" = "rule_only" ] || [ "$worker_count" -le 1 ]; then
        local model_tag="${judge_keys[0]:-${JUDGE_MODEL_TAG}}"
        bdi_run_stage \
            "gt_proxy" \
            "$output_dir" \
            "$summary_path" \
            env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="gt_proxy" SUMMARY_PATH="$summary_path" \
                LOG_PATH="$main_log" STATUS_PATH="${RUN_ROOT}/status/gt_proxy.json" SPLIT_NAME="$SPLIT_NAME" \
                CASE_IDS_FILE="$CASE_IDS_FILE" HARD_FAIL_POLICY="$HARD_FAIL_POLICY" \
                MAX_BELIEFS="$GT_MAX_BELIEFS" \
                GT_PROXY_JUDGE_MODE="$GT_PROXY_JUDGE_MODE" JUDGE_MODEL_TAG="$model_tag" \
                JUDGE_REQUEST_INTERVAL="$JUDGE_REQUEST_INTERVAL" JUDGE_MAX_RETRIES="$JUDGE_MAX_RETRIES" \
                JUDGE_TEMPERATURE="$JUDGE_TEMPERATURE" \
                bash "${SCRIPT_DIR}/eval_gt_quality.sh"
        return
    fi

    local total_cases
    total_cases="$(bdi_count_case_ids "$CASE_IDS_FILE")"
    local batch_size=$(( (total_cases + worker_count - 1) / worker_count ))
    local effective_worker_count="$worker_count"
    if [ "$total_cases" -lt "$effective_worker_count" ]; then
        effective_worker_count="$total_cases"
    fi
    local judge_model_label
    judge_model_label="$(IFS=,; echo "${judge_keys[*]}")"
    bdi_set_stage_status "gt_proxy" "RUNNING" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"
    {
        echo "GT proxy parallel stage"
        echo "Run ID: $RUN_ID"
        echo "Split: $SPLIT_NAME"
        echo "Judge mode: $GT_PROXY_JUDGE_MODE"
        echo "Workers: $effective_worker_count"
        echo "Total cases: $total_cases"
        echo "Batch size: $batch_size"
    } >> "$main_log"

    local pids=()
    local exit_codes=()
    local i=0
    for i in "${!judge_keys[@]}"; do
        local batch_id=$((i + 1))
        local tag="${judge_keys[$i]}"
        local batch_start=$(( i * batch_size ))
        local this_batch_size="$batch_size"
        if [ "$batch_start" -ge "$total_cases" ]; then
            continue
        fi
        if [ $(( batch_start + this_batch_size )) -gt "$total_cases" ]; then
            this_batch_size=$(( total_cases - batch_start ))
        fi
        local batch_log="${logs_dir}/batch_${batch_id}.log"
        local batch_summary="${judge_batches_dir}/batch_${batch_id}/quality_summary.json"
        echo "batch_${batch_id}: tag=${tag}, start=${batch_start}, size=${this_batch_size:-all}" >> "$main_log"
        env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="gt_proxy" SUMMARY_PATH="$batch_summary" \
            LOG_PATH="$batch_log" STATUS_PATH="${RUN_ROOT}/status/gt_proxy.json" SPLIT_NAME="$SPLIT_NAME" \
            CASE_IDS_FILE="$CASE_IDS_FILE" HARD_FAIL_POLICY="$HARD_FAIL_POLICY" \
            MAX_BELIEFS="$GT_MAX_BELIEFS" \
            GT_PROXY_JUDGE_MODE="$GT_PROXY_JUDGE_MODE" JUDGE_MODEL_TAG="$tag" \
            JUDGE_REQUEST_INTERVAL="$JUDGE_REQUEST_INTERVAL" JUDGE_MAX_RETRIES="$JUDGE_MAX_RETRIES" \
            JUDGE_TEMPERATURE="$JUDGE_TEMPERATURE" BATCH_ID="$batch_id" BATCH_START="$batch_start" \
            BATCH_SIZE="$this_batch_size" \
            bash "${SCRIPT_DIR}/eval_gt_quality.sh" >"$batch_log" 2>&1 &
        pids+=("$!")
    done

    local remaining="${#pids[@]}"
    while [ "$remaining" -gt 0 ]; do
        remaining=0
        for i in "${!pids[@]}"; do
            if kill -0 "${pids[$i]}" 2>/dev/null; then
                remaining=$((remaining + 1))
            elif [ -z "${exit_codes[$i]:-}" ]; then
                if wait "${pids[$i]}"; then exit_codes[$i]=0; else exit_codes[$i]=$?; fi
            fi
        done
        bdi_render_progress
        echo ""
        echo "GT proxy parallel logs: $logs_dir"
        [ "$remaining" -gt 0 ] && sleep "$MONITOR_INTERVAL"
    done

    local failed=0
    for i in "${!exit_codes[@]}"; do
        [ "${exit_codes[$i]}" -ne 0 ] && failed=1
    done
    [ "$failed" -ne 0 ] && { bdi_set_stage_status "gt_proxy" "FAILED" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"; return 1; }

    bdi_merge_stage_results "hard_checks" "$judge_batches_dir" "${output_dir}/hard_checks.jsonl"
    bdi_merge_stage_results "quality_case" "$judge_batches_dir" "${output_dir}/quality_case.jsonl"
    python3 - <<'PY' "${output_dir}/quality_case.jsonl" "$summary_path" "$HARD_FAIL_POLICY" "$judge_model_label"
import json
import sys
from bdi_bench.gt_quality_eval import summarize_quality_outputs

summary = summarize_quality_outputs(
    case_output_path=sys.argv[1],
    summary_output_path=sys.argv[2],
    hard_fail_policy=sys.argv[3],
    judge_model_tag=sys.argv[4],
)
print(json.dumps(summary, ensure_ascii=False, indent=2))
PY
    bdi_set_stage_status "gt_proxy" "SUCCESS" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"
}

run_repeatability() {
    if [ "${SKIP_REPEAT:-0}" = "1" ]; then
        bdi_skip_stage "repeatability" "${RUN_ROOT}/gt_proxy" "${RUN_ROOT}/gt_proxy/repeatability_summary.json"
        return
    fi

    local repeat_api_keys_str=""
    if [ "${#GT_EXTRACT_API_KEYS[@]}" -gt 0 ]; then
        repeat_api_keys_str="$(IFS=,; echo "${GT_EXTRACT_API_KEYS[*]}")"
    fi
    bdi_run_stage \
        "repeatability" \
        "${RUN_ROOT}/gt_proxy" \
        "${RUN_ROOT}/gt_proxy/repeatability_summary.json" \
        env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="repeatability" SUMMARY_PATH="${RUN_ROOT}/gt_proxy/repeatability_summary.json" \
            LOG_PATH="${RUN_ROOT}/logs/repeatability.log" STATUS_PATH="${RUN_ROOT}/status/repeatability.json" SPLIT_NAME="$SPLIT_NAME" \
            MODEL_TAG="$REPEAT_MODEL_TAG" REQUEST_INTERVAL="$REPEAT_REQUEST_INTERVAL" REPEAT_K="$REPEAT_K" \
            REPEAT_SAMPLE_SIZE="$REPEAT_SAMPLE_SIZE" CASE_IDS_FILE="$CASE_IDS_FILE" \
            REPEAT_API_KEYS_STR="$repeat_api_keys_str" \
            bash "${SCRIPT_DIR}/repeat_extract_gt_bdi.sh"
}

run_parallel_agent_extract() {
    local output_dir="${RUN_ROOT}/agent_extract"
    local summary_path="${RUN_ROOT}/manifest/agent_extract_summary.json"
    local main_log="${RUN_ROOT}/logs/agent_extract.log"
    local logs_dir="${RUN_ROOT}/logs/agent_extract"
    mkdir -p "$output_dir" "$logs_dir"
    : > "$main_log"

    local worker_count="${#AGENT_EXTRACT_API_KEYS[@]}"
    if [ "$LLM_POOL_MODE" = "1" ] && [ "$AGENT_EXTRACT_MODE" = "llm" ]; then
        local model_tag="${AGENT_EXTRACT_API_KEYS[0]}"
        local agent_pool_keys_str
        agent_pool_keys_str="$(IFS=,; echo "${AGENT_EXTRACT_API_KEYS[*]}")"
        bdi_run_stage \
            "agent_extract" \
            "$output_dir" \
            "$summary_path" \
            env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="agent_extract" SUMMARY_PATH="$summary_path" \
                LOG_PATH="$main_log" STATUS_PATH="${RUN_ROOT}/status/agent_extract.json" SPLIT_NAME="$SPLIT_NAME" \
                CASE_IDS_FILE="$CASE_IDS_FILE" MODEL_TAG="$model_tag" INPUT_DIR="$AGENT_INPUT_DIR" \
                EXTRACT_MODE="$AGENT_EXTRACT_MODE" TEMPERATURE="$AGENT_EXTRACT_TEMPERATURE" VERIFY_MODE="$AGENT_VERIFY_MODE" \
                QUALITY_PROFILE="$AGENT_QUALITY_PROFILE" VERIFY_QUALITY_PROFILE="$AGENT_VERIFY_QUALITY_PROFILE" \
                MAX_BELIEFS_PER_TURN="$AGENT_MAX_BELIEFS_PER_TURN" BELIEF_MIN_OVERLAP="$AGENT_BELIEF_MIN_OVERLAP" \
                EVIDENCE_CONTEXT_TOP_K="$AGENT_EVIDENCE_CONTEXT_TOP_K" CANDIDATE_TOP_K="$AGENT_CANDIDATE_TOP_K" \
                SUPPORT_TAU="$AGENT_SUPPORT_TAU" PARTIAL_TAU="$AGENT_PARTIAL_TAU" LINK_POLICY="$AGENT_LINK_POLICY" \
                SUPPORT_LABELS="$AGENT_SUPPORT_LABELS" REQUEST_INTERVAL="$AGENT_REQUEST_INTERVAL" MAX_RETRIES="$AGENT_MAX_RETRIES" \
                RETRY_COOLDOWN_INITIAL="$AGENT_RETRY_COOLDOWN_INITIAL" RETRY_COOLDOWN_MAX="$AGENT_RETRY_COOLDOWN_MAX" \
                LLM_POOL_MODE="$LLM_POOL_MODE" LLM_POOL_KEY_TAGS_STR="$agent_pool_keys_str" \
                LLM_POOL_TASK_MAX_ATTEMPTS="$LLM_POOL_TASK_MAX_ATTEMPTS" \
                LLM_POOL_RETRY_COOLDOWN_INITIAL="$LLM_POOL_RETRY_COOLDOWN_INITIAL" \
                LLM_POOL_RETRY_COOLDOWN_MAX="$LLM_POOL_RETRY_COOLDOWN_MAX" \
                LLM_POOL_REQUEST_INTERVAL="$LLM_POOL_REQUEST_INTERVAL" \
                LLM_POOL_PROGRESS_INTERVAL="$LLM_POOL_PROGRESS_INTERVAL" \
                bash "${SCRIPT_DIR}/extract_agent_bdi.sh"
        return
    fi

    if [ "$worker_count" -le 1 ]; then
        local model_tag="${AGENT_EXTRACT_API_KEYS[0]}"
        bdi_run_stage \
            "agent_extract" \
            "$output_dir" \
            "$summary_path" \
            env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="agent_extract" SUMMARY_PATH="$summary_path" \
                LOG_PATH="$main_log" STATUS_PATH="${RUN_ROOT}/status/agent_extract.json" SPLIT_NAME="$SPLIT_NAME" \
                CASE_IDS_FILE="$CASE_IDS_FILE" MODEL_TAG="$model_tag" INPUT_DIR="$AGENT_INPUT_DIR" \
                EXTRACT_MODE="$AGENT_EXTRACT_MODE" TEMPERATURE="$AGENT_EXTRACT_TEMPERATURE" VERIFY_MODE="$AGENT_VERIFY_MODE" \
                QUALITY_PROFILE="$AGENT_QUALITY_PROFILE" VERIFY_QUALITY_PROFILE="$AGENT_VERIFY_QUALITY_PROFILE" \
                MAX_BELIEFS_PER_TURN="$AGENT_MAX_BELIEFS_PER_TURN" BELIEF_MIN_OVERLAP="$AGENT_BELIEF_MIN_OVERLAP" \
                EVIDENCE_CONTEXT_TOP_K="$AGENT_EVIDENCE_CONTEXT_TOP_K" CANDIDATE_TOP_K="$AGENT_CANDIDATE_TOP_K" \
                SUPPORT_TAU="$AGENT_SUPPORT_TAU" PARTIAL_TAU="$AGENT_PARTIAL_TAU" LINK_POLICY="$AGENT_LINK_POLICY" \
                SUPPORT_LABELS="$AGENT_SUPPORT_LABELS" REQUEST_INTERVAL="$AGENT_REQUEST_INTERVAL" MAX_RETRIES="$AGENT_MAX_RETRIES" \
                RETRY_COOLDOWN_INITIAL="$AGENT_RETRY_COOLDOWN_INITIAL" RETRY_COOLDOWN_MAX="$AGENT_RETRY_COOLDOWN_MAX" \
                bash "${SCRIPT_DIR}/extract_agent_bdi.sh"
        return
    fi

    local total_cases
    total_cases="$(bdi_count_case_ids "$CASE_IDS_FILE")"
    local batch_size=$(( (total_cases + worker_count - 1) / worker_count ))
    local effective_worker_count="$worker_count"
    if [ "$total_cases" -lt "$effective_worker_count" ]; then
        effective_worker_count="$total_cases"
    fi
    bdi_set_stage_status "agent_extract" "RUNNING" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"
    echo "Agent extract parallel workers=${effective_worker_count}" >> "$main_log"

    local pids=()
    local exit_codes=()
    local i=0
    for i in "${!AGENT_EXTRACT_API_KEYS[@]}"; do
        local batch_id=$((i + 1))
        local tag="${AGENT_EXTRACT_API_KEYS[$i]}"
        local batch_start=$(( i * batch_size ))
        local this_max_cases="$batch_size"
        if [ "$batch_start" -ge "$total_cases" ]; then
            continue
        fi
        if [ $(( batch_start + this_max_cases )) -gt "$total_cases" ]; then
            this_max_cases=$(( total_cases - batch_start ))
        fi
        local batch_log="${logs_dir}/batch_${batch_id}.log"
        local batch_summary="${output_dir}/batch_${batch_id}/extract_summary.json"
        env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="agent_extract" SUMMARY_PATH="$batch_summary" \
            LOG_PATH="$batch_log" STATUS_PATH="${RUN_ROOT}/status/agent_extract.json" SPLIT_NAME="$SPLIT_NAME" \
            CASE_IDS_FILE="$CASE_IDS_FILE" MODEL_TAG="$tag" INPUT_DIR="$AGENT_INPUT_DIR" \
            EXTRACT_MODE="$AGENT_EXTRACT_MODE" TEMPERATURE="$AGENT_EXTRACT_TEMPERATURE" VERIFY_MODE="$AGENT_VERIFY_MODE" \
            QUALITY_PROFILE="$AGENT_QUALITY_PROFILE" VERIFY_QUALITY_PROFILE="$AGENT_VERIFY_QUALITY_PROFILE" \
            MAX_BELIEFS_PER_TURN="$AGENT_MAX_BELIEFS_PER_TURN" BELIEF_MIN_OVERLAP="$AGENT_BELIEF_MIN_OVERLAP" \
            EVIDENCE_CONTEXT_TOP_K="$AGENT_EVIDENCE_CONTEXT_TOP_K" CANDIDATE_TOP_K="$AGENT_CANDIDATE_TOP_K" \
            SUPPORT_TAU="$AGENT_SUPPORT_TAU" PARTIAL_TAU="$AGENT_PARTIAL_TAU" LINK_POLICY="$AGENT_LINK_POLICY" \
            SUPPORT_LABELS="$AGENT_SUPPORT_LABELS" REQUEST_INTERVAL="$AGENT_REQUEST_INTERVAL" MAX_RETRIES="$AGENT_MAX_RETRIES" \
            RETRY_COOLDOWN_INITIAL="$AGENT_RETRY_COOLDOWN_INITIAL" RETRY_COOLDOWN_MAX="$AGENT_RETRY_COOLDOWN_MAX" \
            BATCH_ID="$batch_id" BATCH_START="$batch_start" MAX_CASES="$this_max_cases" \
            bash "${SCRIPT_DIR}/extract_agent_bdi.sh" >"$batch_log" 2>&1 &
        pids+=("$!")
    done
    local remaining="${#pids[@]}"
    while [ "$remaining" -gt 0 ]; do
        remaining=0
        for i in "${!pids[@]}"; do
            if kill -0 "${pids[$i]}" 2>/dev/null; then
                remaining=$((remaining + 1))
            elif [ -z "${exit_codes[$i]:-}" ]; then
                if wait "${pids[$i]}"; then exit_codes[$i]=0; else exit_codes[$i]=$?; fi
            fi
        done
        bdi_render_progress
        echo ""
        echo "Agent extract parallel logs: $logs_dir"
        [ "$remaining" -gt 0 ] && sleep "$MONITOR_INTERVAL"
    done
    local failed=0
    for i in "${!exit_codes[@]}"; do
        [ "${exit_codes[$i]}" -ne 0 ] && failed=1
    done
    [ "$failed" -ne 0 ] && { bdi_set_stage_status "agent_extract" "FAILED" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"; return 1; }
    # 每个并行 session 都要把 agent_extract 的全部中间产物 merge 回当前 session 根目录，
    # 后续的 agent_proxy / compare / benchmark summary 都直接读取这些 session 级聚合文件。
    bdi_merge_stage_results "agent_cases" "$output_dir" "${output_dir}/bdi_cases_from_output.jsonl"
    bdi_merge_stage_results "agent_raw_traces" "$output_dir" "${output_dir}/bdi_raw_traces_from_output.jsonl"
    bdi_merge_stage_results "agent_extracted" "$output_dir" "${output_dir}/bdi_extracted_from_output.jsonl"
    bdi_merge_stage_results "agent_verified" "$output_dir" "${output_dir}/bdi_verified_from_output.jsonl"
    bdi_merge_stage_results "agent_bdi" "$output_dir" "${output_dir}/bdi_agent_traces_from_output.jsonl"
    bdi_write_json_summary "$summary_path" "$(python3 - <<'PY' "$output_dir" "$effective_worker_count" "$total_cases"
import json, sys
from pathlib import Path
output_dir = Path(sys.argv[1])
merged_files = {
    'cases_path': output_dir / 'bdi_cases_from_output.jsonl',
    'raw_traces_path': output_dir / 'bdi_raw_traces_from_output.jsonl',
    'extracted_path': output_dir / 'bdi_extracted_from_output.jsonl',
    'verified_path': output_dir / 'bdi_verified_from_output.jsonl',
    'agent_traces_path': output_dir / 'bdi_agent_traces_from_output.jsonl',
}
counts = {
    key.replace('_path', '_rows'): (sum(1 for _ in path.open('r', encoding='utf-8')) if path.exists() else 0)
    for key, path in merged_files.items()
}
payload = {
    'stage': 'agent_extract',
    'mode': 'parallel',
    'worker_count': int(sys.argv[2]),
    'selected_cases': int(sys.argv[3]),
}
payload.update({key: str(path) for key, path in merged_files.items()})
payload.update(counts)
print(json.dumps(payload))
PY
)"
    bdi_set_stage_status "agent_extract" "SUCCESS" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"
}

run_parallel_compare() {
    local output_dir="${RUN_ROOT}/compare"
    local summary_path="${RUN_ROOT}/manifest/compare_summary.json"
    local main_log="${RUN_ROOT}/logs/compare.log"
    local logs_dir="${RUN_ROOT}/logs/compare"
    mkdir -p "$output_dir" "$logs_dir"
    : > "$main_log"

    if [ "$COMPARE_POOL_MODE" = "1" ]; then
        local project_root
        project_root="$(bdi_project_root)"
        local key_file="${COMPARE_API_KEYS_FILE:-}"
        local key_args=()
        if [ -n "$key_file" ]; then
            key_args+=(--key-file-path "$key_file")
        else
            for tag in "${COMPARE_API_KEYS[@]}"; do
                key_args+=(--key-tag "$tag")
            done
        fi
        bdi_set_stage_status "compare" "RUNNING" "$output_dir" "$summary_path" "$main_log" "pool workers=${#COMPARE_API_KEYS[@]}"
        {
            echo "Compare pool mode"
            echo "Key source: ${key_file:-COMPARE_API_KEYS array}"
            echo "Pool workers: ${#COMPARE_API_KEYS[@]}"
            echo "Request interval: ${COMPARE_REQUEST_INTERVAL}s"
            echo "Task max attempts: ${COMPARE_TASK_MAX_ATTEMPTS}"
            echo "Retry cooldown: ${COMPARE_RETRY_COOLDOWN_INITIAL}s -> ${COMPARE_RETRY_COOLDOWN_MAX}s"
        } >> "$main_log"
        set +e
        python3 -m bdi_bench.compare_pool \
            --gt-bdi-path "${RUN_ROOT}/gt_extract/gt_bdi.jsonl" \
            --agent-traces-path "${RUN_ROOT}/agent_extract/bdi_agent_traces_from_output.jsonl" \
            --output-path "${output_dir}/comparison.jsonl" \
            --checkpoint-path "${output_dir}/judge_results.jsonl" \
            --config-list-path "${project_root}/configs/config_list.json" \
            "${key_args[@]}" \
            --summary-path "$summary_path" \
            --log-path "$main_log" \
            --temperature "$COMPARE_TEMPERATURE" \
            --l2-threshold "$COMPARE_L2_THRESHOLD" \
            --l3-range-low "$COMPARE_L3_RANGE_LOW" \
            --l3-range-high "$COMPARE_L3_RANGE_HIGH" \
            --request-interval "$COMPARE_REQUEST_INTERVAL" \
            --task-max-attempts "$COMPARE_TASK_MAX_ATTEMPTS" \
            --retry-cooldown-initial "$COMPARE_RETRY_COOLDOWN_INITIAL" \
            --retry-cooldown-max "$COMPARE_RETRY_COOLDOWN_MAX" \
            --progress-interval "$COMPARE_PROGRESS_INTERVAL" \
            >>"$main_log" 2>&1 &
        local pid=$!
        while kill -0 "$pid" 2>/dev/null; do
            bdi_render_progress
            echo ""
            echo "Current log: $main_log"
            sleep "$MONITOR_INTERVAL"
        done
        wait "$pid"
        local exit_code=$?
        set -e
        if [ "$exit_code" -eq 0 ]; then
            bdi_set_stage_status "compare" "SUCCESS" "$output_dir" "$summary_path" "$main_log" "pool"
        else
            bdi_set_stage_status "compare" "FAILED" "$output_dir" "$summary_path" "$main_log" "pool"
        fi
        bdi_render_progress
        echo ""
        echo "Stage log: $main_log"
        return "$exit_code"
    fi

    local worker_count="${#COMPARE_API_KEYS[@]}"
    if [ "$worker_count" -le 1 ]; then
        local model_tag="${COMPARE_API_KEYS[0]}"
        bdi_run_stage \
            "compare" \
            "$output_dir" \
            "$summary_path" \
            env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="compare" SUMMARY_PATH="$summary_path" \
                LOG_PATH="$main_log" STATUS_PATH="${RUN_ROOT}/status/compare.json" SPLIT_NAME="$SPLIT_NAME" \
                CASE_IDS_FILE="$CASE_IDS_FILE" MODEL_TAG="$model_tag" L2_THRESHOLD="$COMPARE_L2_THRESHOLD" \
                L3_RANGE_LOW="$COMPARE_L3_RANGE_LOW" L3_RANGE_HIGH="$COMPARE_L3_RANGE_HIGH" \
                TEMPERATURE="$COMPARE_TEMPERATURE" REQUEST_INTERVAL="$COMPARE_REQUEST_INTERVAL" \
                bash "${SCRIPT_DIR}/compare_bdi.sh"
        return
    fi

    local total_cases
    total_cases="$(bdi_count_case_ids "$CASE_IDS_FILE")"
    local batch_size=$(( (total_cases + worker_count - 1) / worker_count ))
    local effective_worker_count="$worker_count"
    if [ "$total_cases" -lt "$effective_worker_count" ]; then
        effective_worker_count="$total_cases"
    fi
    bdi_set_stage_status "compare" "RUNNING" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"
    echo "Compare parallel workers=${effective_worker_count}" >> "$main_log"

    local pids=()
    local exit_codes=()
    local i=0
    for i in "${!COMPARE_API_KEYS[@]}"; do
        local batch_id=$((i + 1))
        local tag="${COMPARE_API_KEYS[$i]}"
        local batch_start=$(( i * batch_size ))
        local this_batch_size="$batch_size"
        if [ "$batch_start" -ge "$total_cases" ]; then
            continue
        fi
        if [ $(( batch_start + this_batch_size )) -gt "$total_cases" ]; then
            this_batch_size=$(( total_cases - batch_start ))
        fi
        local batch_log="${logs_dir}/batch_${batch_id}.log"
        local batch_summary="${output_dir}/batch_${batch_id}/compare_summary.json"
        env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="compare" SUMMARY_PATH="$batch_summary" \
            LOG_PATH="$batch_log" STATUS_PATH="${RUN_ROOT}/status/compare.json" SPLIT_NAME="$SPLIT_NAME" \
            CASE_IDS_FILE="$CASE_IDS_FILE" MODEL_TAG="$tag" L2_THRESHOLD="$COMPARE_L2_THRESHOLD" \
            L3_RANGE_LOW="$COMPARE_L3_RANGE_LOW" L3_RANGE_HIGH="$COMPARE_L3_RANGE_HIGH" \
            TEMPERATURE="$COMPARE_TEMPERATURE" REQUEST_INTERVAL="$COMPARE_REQUEST_INTERVAL" \
            BATCH_ID="$batch_id" BATCH_START="$batch_start" BATCH_SIZE="$this_batch_size" \
            bash "${SCRIPT_DIR}/compare_bdi.sh" >"$batch_log" 2>&1 &
        pids+=("$!")
    done
    local remaining="${#pids[@]}"
    while [ "$remaining" -gt 0 ]; do
        remaining=0
        for i in "${!pids[@]}"; do
            if kill -0 "${pids[$i]}" 2>/dev/null; then
                remaining=$((remaining + 1))
            elif [ -z "${exit_codes[$i]:-}" ]; then
                if wait "${pids[$i]}"; then exit_codes[$i]=0; else exit_codes[$i]=$?; fi
            fi
        done
        bdi_render_progress
        echo ""
        echo "Compare parallel logs: $logs_dir"
        [ "$remaining" -gt 0 ] && sleep "$MONITOR_INTERVAL"
    done
    local failed=0
    for i in "${!exit_codes[@]}"; do
        [ "${exit_codes[$i]}" -ne 0 ] && failed=1
    done
    [ "$failed" -ne 0 ] && { bdi_set_stage_status "compare" "FAILED" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"; return 1; }
    bdi_merge_stage_results "comparison" "$output_dir" "${output_dir}/comparison.jsonl"
    bdi_write_json_summary "$summary_path" "$(python3 - <<'PY' "$output_dir" "$effective_worker_count" "$total_cases"
import json, sys
from pathlib import Path
merged = Path(sys.argv[1]) / 'comparison.jsonl'
rows = sum(1 for _ in merged.open('r', encoding='utf-8')) if merged.exists() else 0
print(json.dumps({'stage':'compare','mode':'parallel','worker_count':int(sys.argv[2]),'selected_cases':int(sys.argv[3]),'merged_output_path':str(merged),'merged_rows':rows}))
PY
)"
    bdi_set_stage_status "compare" "SUCCESS" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"
}

run_parallel_agent_proxy() {
    local output_dir="${RUN_ROOT}/agent_proxy"
    local summary_path="${RUN_ROOT}/manifest/agent_proxy_summary.json"
    local main_log="${RUN_ROOT}/logs/agent_proxy.log"
    local logs_dir="${RUN_ROOT}/logs/agent_proxy"
    mkdir -p "$output_dir" "$logs_dir"
    : > "$main_log"

    if [ "$SKIP_AGENT_PROXY" = "1" ] || [ "$ENABLE_AGENT_PROXY" != "1" ]; then
        bdi_skip_stage "agent_proxy" "$output_dir" "$summary_path"
        return
    fi

    local judge_mode="rule_only"
    if [ "$ENABLE_AGENT_SEMANTIC_JUDGE" = "1" ]; then
        judge_mode="hybrid"
    fi

    local judge_keys=("${AGENT_JUDGE_API_KEYS[@]}")
    if [ "${#judge_keys[@]}" -eq 0 ]; then
        judge_keys=("${AGENT_EXTRACT_API_KEYS[@]}")
    fi
    if [ -z "$AGENT_JUDGE_MODEL_TAG" ] && [ "${#judge_keys[@]}" -gt 0 ]; then
        AGENT_JUDGE_MODEL_TAG="${judge_keys[0]}"
    fi

    local worker_count="${#judge_keys[@]}"
    if [ "$LLM_POOL_MODE" = "1" ] && [ "$judge_mode" = "hybrid" ]; then
        local project_root
        project_root="$(bdi_project_root)"
        local key_args=()
        for tag in "${judge_keys[@]}"; do
            key_args+=(--key_tag "$tag")
        done
        bdi_set_stage_status "agent_proxy" "RUNNING" "$output_dir" "$summary_path" "$main_log" "pool workers=${worker_count}"
        {
            echo "Agent proxy pool mode"
            echo "Pool workers: ${worker_count}"
            echo "Request interval: ${LLM_POOL_REQUEST_INTERVAL}s"
            echo "Task max attempts: ${LLM_POOL_TASK_MAX_ATTEMPTS}"
            echo "Retry cooldown: ${LLM_POOL_RETRY_COOLDOWN_INITIAL}s -> ${LLM_POOL_RETRY_COOLDOWN_MAX}s"
        } >> "$main_log"
        set +e
        python3 -m bdi_bench.agent_semantic_eval \
            --bdi_cases "${RUN_ROOT}/agent_extract/bdi_cases_from_output.jsonl" \
            --verified "${RUN_ROOT}/agent_extract/bdi_verified_from_output.jsonl" \
            --agent_traces "${RUN_ROOT}/agent_extract/bdi_agent_traces_from_output.jsonl" \
            --case_output "${output_dir}/semantic_case.jsonl" \
            --summary_output "${output_dir}/semantic_summary.json" \
            --judge_mode "$judge_mode" \
            --config_list_path "${project_root}/configs/config_list.json" \
            --judge_temperature "$AGENT_JUDGE_TEMPERATURE" \
            --hard_fail_policy "$AGENT_PROXY_HARD_FAIL_POLICY" \
            --max_beliefs_per_case "$AGENT_PROXY_MAX_BELIEFS_PER_CASE" \
            --case_ids_file "$CASE_IDS_FILE" \
            --pool_mode \
            "${key_args[@]}" \
            --checkpoint_path "${output_dir}/semantic_judge_tasks.jsonl" \
            --pool_task_max_attempts "$LLM_POOL_TASK_MAX_ATTEMPTS" \
            --pool_retry_cooldown_initial "$LLM_POOL_RETRY_COOLDOWN_INITIAL" \
            --pool_retry_cooldown_max "$LLM_POOL_RETRY_COOLDOWN_MAX" \
            --pool_request_interval "$LLM_POOL_REQUEST_INTERVAL" \
            --pool_progress_interval "$LLM_POOL_PROGRESS_INTERVAL" \
            --pool_log_path "$main_log" \
            >>"$main_log" 2>&1 &
        local pid=$!
        while kill -0 "$pid" 2>/dev/null; do
            bdi_render_progress
            echo ""
            echo "Current log: $main_log"
            sleep "$MONITOR_INTERVAL"
        done
        wait "$pid"
        local exit_code=$?
        if [ "$exit_code" -eq 0 ]; then
            python3 - <<'PY' "$output_dir" >>"$main_log" 2>&1
import json
import sys
from pathlib import Path

from bdi_bench.agent_proxy_eval import evaluate_agent_proxy

output_dir = Path(sys.argv[1])
summary = evaluate_agent_proxy(
    verified_path=str(Path(output_dir).parent / "agent_extract" / "bdi_verified_from_output.jsonl"),
    semantic_case_path=str(output_dir / "semantic_case.jsonl"),
    case_output_path=str(output_dir / "agent_proxy_case.jsonl"),
    summary_output_path=str(output_dir / "agent_proxy_summary.json"),
)
print(json.dumps(summary, ensure_ascii=False, indent=2))
PY
            exit_code=$?
        fi
        set -e
        if [ "$exit_code" -eq 0 ]; then
            bdi_write_json_summary "$summary_path" "$(python3 - <<'PY' "$output_dir" "$worker_count"
import json, sys
from pathlib import Path

payload = {
    "stage": "agent_proxy",
    "mode": "pool",
    "worker_count": int(sys.argv[2]),
    "semantic_case_path": str(Path(sys.argv[1]) / "semantic_case.jsonl"),
    "semantic_summary_path": str(Path(sys.argv[1]) / "semantic_summary.json"),
    "agent_proxy_case_path": str(Path(sys.argv[1]) / "agent_proxy_case.jsonl"),
    "agent_proxy_summary_path": str(Path(sys.argv[1]) / "agent_proxy_summary.json"),
}
print(json.dumps(payload))
PY
)"
            bdi_set_stage_status "agent_proxy" "SUCCESS" "$output_dir" "$summary_path" "$main_log" "pool workers=${worker_count}"
        else
            bdi_set_stage_status "agent_proxy" "FAILED" "$output_dir" "$summary_path" "$main_log" "pool workers=${worker_count}"
        fi
        bdi_render_progress
        echo ""
        echo "Stage log: $main_log"
        return "$exit_code"
    fi

    if [ "$worker_count" -le 1 ]; then
        local model_tag="${AGENT_JUDGE_MODEL_TAG:-${judge_keys[0]}}"
        bdi_run_stage \
            "agent_proxy" \
            "$output_dir" \
            "$summary_path" \
            env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="agent_proxy" SUMMARY_PATH="$summary_path" \
                LOG_PATH="$main_log" STATUS_PATH="${RUN_ROOT}/status/agent_proxy.json" SPLIT_NAME="$SPLIT_NAME" \
                CASE_IDS_FILE="$CASE_IDS_FILE" AGENT_PROXY_JUDGE_MODE="$judge_mode" \
                AGENT_JUDGE_MODEL_TAG="$model_tag" AGENT_JUDGE_REQUEST_INTERVAL="$AGENT_JUDGE_REQUEST_INTERVAL" \
                AGENT_JUDGE_MAX_RETRIES="$AGENT_JUDGE_MAX_RETRIES" AGENT_JUDGE_TEMPERATURE="$AGENT_JUDGE_TEMPERATURE" \
                AGENT_PROXY_HARD_FAIL_POLICY="$AGENT_PROXY_HARD_FAIL_POLICY" \
                AGENT_PROXY_MAX_BELIEFS_PER_CASE="$AGENT_PROXY_MAX_BELIEFS_PER_CASE" \
                bash "${SCRIPT_DIR}/eval_agent_proxy.sh"
        return
    fi

    local total_cases
    total_cases="$(bdi_count_case_ids "$CASE_IDS_FILE")"
    local batch_size=$(( (total_cases + worker_count - 1) / worker_count ))
    local effective_worker_count="$worker_count"
    if [ "$total_cases" -lt "$effective_worker_count" ]; then
        effective_worker_count="$total_cases"
    fi
    bdi_set_stage_status "agent_proxy" "RUNNING" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"
    echo "Agent proxy parallel workers=${effective_worker_count}" >> "$main_log"

    local pids=()
    local exit_codes=()
    local i=0
    for i in "${!judge_keys[@]}"; do
        local batch_id=$((i + 1))
        local tag="${judge_keys[$i]}"
        local batch_start=$(( i * batch_size ))
        local this_batch_size="$batch_size"
        if [ "$batch_start" -ge "$total_cases" ]; then
            continue
        fi
        if [ $(( batch_start + this_batch_size )) -gt "$total_cases" ]; then
            this_batch_size=$(( total_cases - batch_start ))
        fi
        local batch_log="${logs_dir}/batch_${batch_id}.log"
        local batch_summary="${output_dir}/judge_batches/batch_${batch_id}/stage_summary.json"
        env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="agent_proxy" SUMMARY_PATH="$batch_summary" \
            LOG_PATH="$batch_log" STATUS_PATH="${RUN_ROOT}/status/agent_proxy.json" SPLIT_NAME="$SPLIT_NAME" \
            CASE_IDS_FILE="$CASE_IDS_FILE" AGENT_PROXY_JUDGE_MODE="$judge_mode" \
            AGENT_JUDGE_MODEL_TAG="$tag" AGENT_JUDGE_REQUEST_INTERVAL="$AGENT_JUDGE_REQUEST_INTERVAL" \
            AGENT_JUDGE_MAX_RETRIES="$AGENT_JUDGE_MAX_RETRIES" AGENT_JUDGE_TEMPERATURE="$AGENT_JUDGE_TEMPERATURE" \
            AGENT_PROXY_HARD_FAIL_POLICY="$AGENT_PROXY_HARD_FAIL_POLICY" \
            AGENT_PROXY_MAX_BELIEFS_PER_CASE="$AGENT_PROXY_MAX_BELIEFS_PER_CASE" \
            BATCH_ID="$batch_id" BATCH_START="$batch_start" BATCH_SIZE="$this_batch_size" \
            bash "${SCRIPT_DIR}/eval_agent_proxy.sh" >"$batch_log" 2>&1 &
        pids+=("$!")
    done

    local remaining="${#pids[@]}"
    while [ "$remaining" -gt 0 ]; do
        remaining=0
        for i in "${!pids[@]}"; do
            if kill -0 "${pids[$i]}" 2>/dev/null; then
                remaining=$((remaining + 1))
            elif [ -z "${exit_codes[$i]:-}" ]; then
                if wait "${pids[$i]}"; then exit_codes[$i]=0; else exit_codes[$i]=$?; fi
            fi
        done
        bdi_render_progress
        echo ""
        echo "Agent proxy parallel logs: $logs_dir"
        [ "$remaining" -gt 0 ] && sleep "$MONITOR_INTERVAL"
    done
    local failed=0
    for i in "${!exit_codes[@]}"; do
        [ "${exit_codes[$i]}" -ne 0 ] && failed=1
    done
    [ "$failed" -ne 0 ] && { bdi_set_stage_status "agent_proxy" "FAILED" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"; return 1; }

    bdi_merge_stage_results "semantic_case" "${output_dir}/judge_batches" "${output_dir}/semantic_case.jsonl"
    bdi_merge_stage_results "agent_proxy_case" "${output_dir}/judge_batches" "${output_dir}/agent_proxy_case.jsonl"
    python3 - <<'PY' "$output_dir" "$AGENT_JUDGE_MODEL_TAG"
import json
import sys
from pathlib import Path

from bdi_bench.agent_proxy_eval import evaluate_agent_proxy
from bdi_bench.agent_semantic_eval import summarize_agent_semantics

output_dir = Path(sys.argv[1])
judge_model_tag = sys.argv[2] if sys.argv[2] else None
semantic_case_path = output_dir / "semantic_case.jsonl"
proxy_case_path = output_dir / "agent_proxy_case.jsonl"
semantic_summary = summarize_agent_semantics(
    case_output_path=str(semantic_case_path),
    summary_output_path=str(output_dir / "semantic_summary.json"),
    judge_model_tag=judge_model_tag,
)
proxy_summary = evaluate_agent_proxy(
    verified_path=str(Path(output_dir).parent / "agent_extract" / "bdi_verified_from_output.jsonl"),
    semantic_case_path=str(semantic_case_path),
    case_output_path=str(proxy_case_path),
    summary_output_path=str(output_dir / "agent_proxy_summary.json"),
)
print(json.dumps({"semantic_summary": semantic_summary, "agent_proxy_summary": proxy_summary}, ensure_ascii=False))
PY
    bdi_write_json_summary "$summary_path" "$(python3 - <<'PY' "$output_dir" "$effective_worker_count" "$total_cases"
import json, sys
from pathlib import Path

payload = {
    "stage": "agent_proxy",
    "mode": "parallel",
    "worker_count": int(sys.argv[2]),
    "selected_cases": int(sys.argv[3]),
    "semantic_case_path": str(Path(sys.argv[1]) / "semantic_case.jsonl"),
    "semantic_summary_path": str(Path(sys.argv[1]) / "semantic_summary.json"),
    "agent_proxy_case_path": str(Path(sys.argv[1]) / "agent_proxy_case.jsonl"),
    "agent_proxy_summary_path": str(Path(sys.argv[1]) / "agent_proxy_summary.json"),
}
print(json.dumps(payload))
PY
)"
    bdi_set_stage_status "agent_proxy" "SUCCESS" "$output_dir" "$summary_path" "$main_log" "parallel workers=${effective_worker_count}"
}

bdi_init_run_context "$RUN_MODE" "$SPLIT_NAME"
bdi_prepare_case_ids "$SPLIT_NAME" "${RUN_ROOT}/manifest/${SPLIT_NAME}_case_ids.txt"

echo "=========================================="
echo "Benchmark Outer Loop"
echo "=========================================="
echo "Run ID:           $RUN_ID"
echo "Run Root:         $RUN_ROOT"
echo "Split Name:       $SPLIT_NAME"
echo "Case IDs File:    $CASE_IDS_FILE"
echo "Monitor Interval: ${MONITOR_INTERVAL}s"
echo "GT Workers:       ${#GT_EXTRACT_API_KEYS[@]}"
echo "LLM Pool Mode:    ${LLM_POOL_MODE}"
echo "LLM Pool Attempts:${LLM_POOL_TASK_MAX_ATTEMPTS}"
echo "LLM Pool Interval:${LLM_POOL_REQUEST_INTERVAL}s"
if [ "${#JUDGE_API_KEYS[@]}" -gt 0 ]; then
    echo "GT Judge Workers: ${#JUDGE_API_KEYS[@]}"
else
    echo "GT Judge Workers: ${#GT_EXTRACT_API_KEYS[@]} (reuse gt workers)"
fi
echo "Repeat Workers:   ${#GT_EXTRACT_API_KEYS[@]} (reuse gt workers)"
echo "Agent Workers:    ${#AGENT_EXTRACT_API_KEYS[@]}"
echo "GT Proxy Skip:    ${SKIP_GT_PROXY}"
echo "Agent Proxy Skip: ${SKIP_AGENT_PROXY}"
echo "Agent Judge On:   ${ENABLE_AGENT_PROXY}"
echo "Compare Workers:  ${#COMPARE_API_KEYS[@]}"
echo "Compare Pool:     ${COMPARE_POOL_MODE}"
echo "Compare Interval: ${COMPARE_REQUEST_INTERVAL}s"
echo "=========================================="

run_parallel_gt_extract
run_parallel_gt_proxy
run_repeatability
run_parallel_agent_extract
run_parallel_agent_proxy
run_parallel_compare

bdi_run_stage \
    "metrics" \
    "${RUN_ROOT}/metrics" \
    "${RUN_ROOT}/manifest/metrics_stage_summary.json" \
    env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="metrics" SUMMARY_PATH="${RUN_ROOT}/manifest/metrics_stage_summary.json" \
        LOG_PATH="${RUN_ROOT}/logs/metrics.log" STATUS_PATH="${RUN_ROOT}/status/metrics.json" SPLIT_NAME="$SPLIT_NAME" \
        CASE_IDS_FILE="$CASE_IDS_FILE" bash "${SCRIPT_DIR}/eval_metrics.sh"

bdi_run_stage \
    "benchmark_summary" \
    "${RUN_ROOT}/benchmark_summary" \
    "${RUN_ROOT}/manifest/benchmark_summary_stage_summary.json" \
    env RUN_ROOT="$RUN_ROOT" RUN_ID="$RUN_ID" STAGE_NAME="benchmark_summary" SUMMARY_PATH="${RUN_ROOT}/manifest/benchmark_summary_stage_summary.json" \
        LOG_PATH="${RUN_ROOT}/logs/benchmark_summary.log" STATUS_PATH="${RUN_ROOT}/status/benchmark_summary.json" SPLIT_NAME="$SPLIT_NAME" \
        CASE_IDS_FILE="$CASE_IDS_FILE" BASELINE_RUN_ID="$BASELINE_RUN_ID" BASELINE_RUN_ROOT="$BASELINE_RUN_ROOT" \
        ENABLE_GUARDRAIL_AUDIT="$ENABLE_GUARDRAIL_AUDIT" AUDIT_MODEL_TAG="$AUDIT_MODEL_TAG" AUDIT_SAMPLE_SIZE="$AUDIT_SAMPLE_SIZE" \
        AUDIT_REQUEST_INTERVAL="$AUDIT_REQUEST_INTERVAL" bash "${SCRIPT_DIR}/eval_benchmark_summary.sh"

bdi_render_progress
echo ""
echo "Run complete."
echo "Run root:                 $RUN_ROOT"
echo "GT extract output:        $RUN_ROOT/gt_extract/gt_bdi.jsonl"
echo "Agent traces:             $RUN_ROOT/agent_extract/bdi_agent_traces_from_output.jsonl"
echo "Agent proxy summary:      $RUN_ROOT/agent_proxy/agent_proxy_summary.json"
echo "Comparison:               $RUN_ROOT/compare/comparison.jsonl"
echo "Metrics summary:          $RUN_ROOT/metrics/gt_metrics_summary.json"
echo "Benchmark summary:        $RUN_ROOT/benchmark_summary/benchmark_summary.json"
echo "Run manifest:             $RUN_MANIFEST_PATH"
