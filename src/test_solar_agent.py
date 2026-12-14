"""실제 Upstage Solar API 연동 테스트 (Function Calling 전체 흐름)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import agent

try:
    ag = agent.SolarAgent()
except agent.AgentError as e:
    print("AGENT ERROR:", e)
    sys.exit(1)

print(f"[agent] model={ag.model}, base_url={agent.UPSTAGE_BASE_URL}")
result = ag.run("Java와 Spring을 알고 있습니다", job_group="Backend",
                career_group="신입/경력무관")
print()
print("=== 호출된 도구 ===")
for call in result["tool_log"]:
    print(f"- {call['tool']}({json.dumps(call['arguments'], ensure_ascii=False)[:100]})")
    print(f"    -> {call['summary']}")
print()
print("=== Solar 답변 ===")
print(result["answer"])
print("SOLAR TEST DONE")
