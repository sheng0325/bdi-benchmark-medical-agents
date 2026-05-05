#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

# ======================================================================
# ★ 配置区 - 日常只改这里 ★
# ======================================================================
#
# 这是 Agent 内循环入口：
#   agent_extract -> agent_proxy
#
# 你日常主要只需要改下面这段。每个参数前面都写了作用。
# 推荐顺序：
#   1) 先看 SPLIT_NAME / session 并行 key
#   2) 再看 agent_extract 参数
#   3) 最后看 agent semantic judge / agent_proxy 参数
# ======================================================================
RUN_MODE="agent_proxy"
# SPLIT_NAME:
# - 这次跑哪个 case 子集
# - pilot: 小样本快速验证
# - dev: 中等规模验证
# - confirmatory: 更大规模验证
SPLIT_NAME="${SPLIT_NAME:-pilot}"
# MONITOR_INTERVAL:
# - 终端进度面板刷新间隔，单位秒
# - 越小刷新越频繁
MONITOR_INTERVAL="${MONITOR_INTERVAL:-10}"

# SESSION_API_KEYS:
# - 当前 session 共用的一组提取 key
# - agent_extract 默认直接复用这组 key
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
AGENT_EXTRACT_API_KEYS=("${SESSION_API_KEYS[@]}")

# AGENT_JUDGE_API_KEYS:
# - agent semantic judge 阶段专门用的并行 worker 列表
# - judge 阶段默认使用你给的 judge-deepseek-001 到 010
# - 如果你删成空数组，代码会自动复用 AGENT_EXTRACT_API_KEYS
AGENT_JUDGE_API_KEYS=("${SESSION_API_KEYS[@]}")

# ======================================================================
# Agent extract 参数
# 这一段控制“从原始对话日志抽 Agent BDI”
# ======================================================================

# AGENT_INPUT_DIR:
# - 原始对话输入目录
# - 你换实验目录、模型输出目录时通常改这里
AGENT_INPUT_DIR="${AGENT_INPUT_DIR:-output/MAC/inital/deepseek-chat/4-10/1}"
# AGENT_EXTRACT_MODE:
# - llm: 用 LLM 抽取
# - rule: 规则模式（一般只用于调试）
AGENT_EXTRACT_MODE="${AGENT_EXTRACT_MODE:-llm}"
# AGENT_EXTRACT_TEMPERATURE:
# - agent_extract 自己的 LLM temperature
# - 这个只影响“Agent BDI 抽取”
# - 不影响后面的 semantic judge
# - 一般建议从 0.0 / 0.1 / 0.2 这几档试
AGENT_EXTRACT_TEMPERATURE="${AGENT_EXTRACT_TEMPERATURE:-0.0}"
# AGENT_VERIFY_MODE:
# - lexical: 规则/词面验证，便宜且快
# - llm: LLM 验证，更慢更贵
AGENT_VERIFY_MODE="${AGENT_VERIFY_MODE:-lexical}"
# AGENT_QUALITY_PROFILE:
# - 抽取阶段的 profile 名称
AGENT_QUALITY_PROFILE="${AGENT_QUALITY_PROFILE:-eval_balanced}"
# AGENT_VERIFY_QUALITY_PROFILE:
# - verify 阶段的 profile 名称
AGENT_VERIFY_QUALITY_PROFILE="${AGENT_VERIFY_QUALITY_PROFILE:-eval_balanced}"
# AGENT_MAX_BELIEFS_PER_TURN:
# - 每个 turn 最多保留多少条 belief
# - 调大更容易提高召回，但也更容易噪声/刷分
AGENT_MAX_BELIEFS_PER_TURN="${AGENT_MAX_BELIEFS_PER_TURN:-6}"
# AGENT_BELIEF_MIN_OVERLAP:
# - belief 与 evidence 的最小 overlap 阈值
# - 越高越严格，belief 会更少
AGENT_BELIEF_MIN_OVERLAP="${AGENT_BELIEF_MIN_OVERLAP:-0.55}"
# AGENT_EVIDENCE_CONTEXT_TOP_K:
# - 抽取 prompt 注入多少条 evidence 候选
AGENT_EVIDENCE_CONTEXT_TOP_K="${AGENT_EVIDENCE_CONTEXT_TOP_K:-12}"
# AGENT_CANDIDATE_TOP_K:
# - verify 阶段最多检查多少条 evidence 候选
AGENT_CANDIDATE_TOP_K="${AGENT_CANDIDATE_TOP_K:-10}"
# AGENT_SUPPORT_TAU:
# - verification score 达到多少算 supported
AGENT_SUPPORT_TAU="${AGENT_SUPPORT_TAU:-0.70}"
# AGENT_PARTIAL_TAU:
# - verification score 达到多少算 partial
AGENT_PARTIAL_TAU="${AGENT_PARTIAL_TAU:-0.45}"
# AGENT_LINK_POLICY:
# - strict / trace
# - strict 更严格，trace 更宽松
AGENT_LINK_POLICY="${AGENT_LINK_POLICY:-strict}"
# AGENT_SUPPORT_LABELS:
# - build agent trace 时保留哪些 support label
# - 默认只保留 supported
AGENT_SUPPORT_LABELS="${AGENT_SUPPORT_LABELS:-supported}"
# AGENT_REQUEST_INTERVAL:
# - agent_extract 每个 worker 自己的 API 间隔，单位秒
AGENT_REQUEST_INTERVAL="${AGENT_REQUEST_INTERVAL:-1}"
# AGENT_MAX_RETRIES:
# - agent_extract 单请求最大重试次数
# - API 短暂失败时会自动冷却后重试
AGENT_MAX_RETRIES="${AGENT_MAX_RETRIES:-5}"
# AGENT_RETRY_COOLDOWN_INITIAL / MAX:
# - agent_extract 请求失败后的冷却秒数
# - 第一次失败用 initial，连续失败会指数退避，最高不超过 max
# - CMD 面板/日志会显示 retry 和 cooldown 信息
AGENT_RETRY_COOLDOWN_INITIAL="${AGENT_RETRY_COOLDOWN_INITIAL:-30}"
AGENT_RETRY_COOLDOWN_MAX="${AGENT_RETRY_COOLDOWN_MAX:-300}"

# ======================================================================
# Agent proxy / semantic judge 参数
# 这一段控制“agent 提取结果的内循环评估”
# ======================================================================

# ENABLE_AGENT_PROXY:
# - 1 = 跑 agent_proxy
# - 0 = 跳过 agent_proxy 阶段
# - 保留兼容旧配置；新配置推荐使用 SKIP_AGENT_PROXY
# SKIP_AGENT_PROXY:
# - 0 = 默认执行 agent_proxy
# - 1 = 跳过 agent_proxy，只跑 agent_extract
# - 用法示例:
#     SKIP_AGENT_PROXY=1 bash bdi_bench/run/run_agent_proxy.sh
SKIP_AGENT_PROXY="${SKIP_AGENT_PROXY:-0}"
ENABLE_AGENT_PROXY="${ENABLE_AGENT_PROXY:-1}"
# ENABLE_AGENT_SEMANTIC_JUDGE:
# - 1 = 开启全量 LLM semantic judge
# - 0 = 不调用 judge，只走 rule_only fallback
ENABLE_AGENT_SEMANTIC_JUDGE="${ENABLE_AGENT_SEMANTIC_JUDGE:-1}"
# AGENT_PROXY_HARD_FAIL_POLICY:
# - hard fail 时怎么处理该 case
# - zero_score = 直接把该 case 的 proxy 分数压成 0
AGENT_PROXY_HARD_FAIL_POLICY="${AGENT_PROXY_HARD_FAIL_POLICY:-zero_score}"
# AGENT_PROXY_MAX_BELIEFS_PER_CASE:
# - agent_proxy 中单个 case 允许的 belief 上限
AGENT_PROXY_MAX_BELIEFS_PER_CASE="${AGENT_PROXY_MAX_BELIEFS_PER_CASE:-30}"
# AGENT_JUDGE_MODEL_TAG:
# - judge 的单 worker fallback tag
# - 正常并行时优先使用 AGENT_JUDGE_API_KEYS
AGENT_JUDGE_MODEL_TAG="${AGENT_JUDGE_MODEL_TAG:-judge-deepseek-001}"
# AGENT_JUDGE_REQUEST_INTERVAL:
# - judge 每个 worker 自己的 API 间隔，单位秒
AGENT_JUDGE_REQUEST_INTERVAL="${AGENT_JUDGE_REQUEST_INTERVAL:-60}"
# AGENT_JUDGE_MAX_RETRIES:
# - judge 单请求最大重试次数
AGENT_JUDGE_MAX_RETRIES="${AGENT_JUDGE_MAX_RETRIES:-3}"
# AGENT_JUDGE_TEMPERATURE:
# - judge 温度，建议固定 0.0，保证稳定
AGENT_JUDGE_TEMPERATURE="${AGENT_JUDGE_TEMPERATURE:-0.0}"

export RUN_MODE SPLIT_NAME MONITOR_INTERVAL

STAGE_ORDER=(agent_extract agent_proxy)

run_parallel_agent_extract() {
    local output_dir="${RUN_ROOT}/agent_extract"
    local summary_path="${RUN_ROOT}/manifest/agent_extract_summary.json"
    local main_log="${RUN_ROOT}/logs/agent_extract.log"
    local logs_dir="${RUN_ROOT}/logs/agent_extract"
    mkdir -p "$output_dir" "$logs_dir"
    : > "$main_log"

    local worker_count="${#AGENT_EXTRACT_API_KEYS[@]}"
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
    # 后续的 agent_proxy / benchmark summary 都直接读取这些 session 级聚合文件。
    bdi_merge_stage_results "agent_cases" "$output_dir" "${output_dir}/bdi_cases_from_output.jsonl"
    bdi_merge_stage_results "agent_raw_traces" "$output_dir" "${output_dir}/bdi_raw_traces_from_output.jsonl"
    bdi_merge_stage_results "agent_extracted" "$output_dir" "${output_dir}/bdi_extracted_from_output.jsonl"
    bdi_merge_stage_results "agent_verified" "$output_dir" "${output_dir}/bdi_verified_from_output.jsonl"
    bdi_merge_stage_results "agent_bdi" "$output_dir" "${output_dir}/bdi_agent_traces_from_output.jsonl"
    bdi_write_json_summary "$summary_path" "$(python3 - <<'PY' "$output_dir" "$worker_count" "$total_cases"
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
echo "Agent Proxy Inner Loop"
echo "=========================================="
echo "Run ID:           $RUN_ID"
echo "Run Root:         $RUN_ROOT"
echo "Split Name:       $SPLIT_NAME"
echo "Case IDs File:    $CASE_IDS_FILE"
echo "Monitor Interval: ${MONITOR_INTERVAL}s"
echo "Agent Workers:    ${#AGENT_EXTRACT_API_KEYS[@]}"
echo "Agent Proxy Skip: ${SKIP_AGENT_PROXY}"
echo "Agent Judge On:   ${ENABLE_AGENT_PROXY}"
echo "=========================================="

run_parallel_agent_extract
run_parallel_agent_proxy

bdi_render_progress
echo ""
echo "Run complete."
echo "Run root:                 $RUN_ROOT"
echo "Agent traces:             $RUN_ROOT/agent_extract/bdi_agent_traces_from_output.jsonl"
echo "Agent semantic summary:   $RUN_ROOT/agent_proxy/semantic_summary.json"
echo "Agent proxy summary:      $RUN_ROOT/agent_proxy/agent_proxy_summary.json"
echo "Run manifest:             $RUN_MANIFEST_PATH"
