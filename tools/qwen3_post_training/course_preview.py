from utils import scoring
from utils.course_protocol import TASKS, read_rows, write
from utils.teaching_evaluation import score_completion


def run_preview(experiment):
    experiment.stage_name = "baseline_and_prompts"
    panel = read_rows(experiment.run / "panels/preview.jsonl")
    summary, official = {}, vars(scoring)
    for number in range(6):
        name = f"P{number}"
        variant = name if number else "original"
        result, folder = experiment.submit(
            "preview_" + name,
            "evaluation",
            variant=variant,
            panel=str(experiment.run / "panels/preview.jsonl"),
            seed=experiment.c["seed"],
            adapter=None,
            policy_version="base",
        )
        rows = read_rows(folder / "rows.jsonl")
        for source, row in zip(panel, rows, strict=True):
            expected = source["diagnostic_prompts"][name] if number else source["prompt"]
            if (
                source["id"] != row["sample_id"]
                or expected != row["prompt"]
                or row["original_prompt"] != source["prompt"]
                or row["expected_answer"] != source["answer"]
                or row["correct"] != score_completion(row, official)["correct"]
                or row.get("thinking_enabled", True) is not experiment.c["evaluation"]["enable_thinking"]
                or row["seed"] != experiment.c["seed"]
                or row["variant"] != variant
                or row["policy_version"] != "base"
                or row["source_split"] != "validation"
            ):
                raise ValueError(f"Invalid prompt evaluation at {name}")
        if not number:
            baseline = rows
        summary[name] = dict(
            metrics=result["metrics"],
            paired_vs_p0={
                task: dict(
                    gain=sum(
                        b["correct"] and not a["correct"]
                        for a, b in zip(baseline, rows)
                        if b["task_type"] == task
                    ),
                    loss=sum(
                        a["correct"] and not b["correct"]
                        for a, b in zip(baseline, rows)
                        if b["task_type"] == task
                    ),
                )
                for task in TASKS
            },
        )
        write(experiment.run / "prompt_summary.json", summary)
