"""Prepare a local review form without the reference answers or agent grades."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "evaluation" / "holdout_run.jsonl"
OUTPUT = ROOT / "data" / "evaluation" / "holdout_human_review_form.md"


def main():
    questions = [json.loads(line) for line in INPUT.read_text(encoding="utf-8").splitlines()]
    lines = ["# 独立题本人复核表", "",
             "这份表只显示首次运行的问题、模型输出和所引原句，不显示参考答案或 Codex 判分。",
             "请先独立判断，再按需查看 `evaluation/new_holdout_questions.json` 和 `evaluation/holdout_agent_review.json` 对照。",
             "教材与课件 PDF 页码均指阅读器页码。每条事实结论要检查原 PDF 页，而非只看模型复制的引文。",
             "请在每题后填写：回答是否完整正确、每条结论的原页支持性、错误原因或修正意见。",
             ""]
    for item in questions:
        lines.extend([f"## {item['id']} · {item['type']}", "",
                      f"**问题：** {item['question']}", "",
                      f"**模型状态：** {item['status']}", "",
                      f"**模型输出：** {item.get('answer', item.get('error', ''))}", ""])
        sources = {row["id"]: row for row in item["sources"]}
        for number, claim in enumerate(item["claims"], 1):
            source = sources.get(claim["source_id"])
            location = f"{source['name']}，PDF 第 {source['page']} 页" if source else "来源未在输出中找到"
            lines.extend([f"**结论 {number}：** {claim['text']}", "",
                          f"**原句与原页：** {location}；“{claim['quote']}”", "",
                          f"- [ ] 结论 {number} 有原页直接支持　[ ] 不支持　[ ] 需进一步核对", ""])
        if not item["claims"]:
            lines.extend(["**本题未显示事实结论。**", ""])
        lines.extend(["- [ ] 回答完整正确　[ ] 回答不完整或错误　[ ] 暂无法判断",
                      "- 复核说明：", ""])
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
