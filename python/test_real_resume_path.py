import sys
from unittest.mock import patch

import ontology_corpus_induction_v1_6 as pipeline


class ExpectedResumePoint(RuntimeError):
    pass


def unexpected_model_call(*args, **kwargs):
    stage_name = kwargs.get(
        "stage_name",
        "unknown stage",
    )

    raise RuntimeError(
        "FAIL: call_model_json() was reached directly "
        "before the expected unfinished relationship pass. "
        f"Stage: {stage_name}"
    )


def intercept_relationship_pass(*args, **kwargs):
    batch_id = kwargs["batch_id"]
    pass_index = kwargs["pass_index"]
    target_subject = kwargs["target_subject"]

    print()
    print("=" * 72)
    print("FIRST NEW RELATIONSHIP PASS INTERCEPTED")
    print("=" * 72)
    print(f"Batch:   {batch_id}")
    print(f"Pass:    {pass_index}")
    print(f"Subject: {target_subject}")
    print()

    if (
        batch_id == "batch_004"
        and pass_index == 14
        and target_subject == "Focusing Ring"
    ):
        raise ExpectedResumePoint(
            "PASS: resume reached exactly "
            "batch_004 relationship pass 14 "
            "(Focusing Ring)."
        )

    raise RuntimeError(
        "FAIL: resume attempted the wrong new "
        "relationship pass: "
        f"{batch_id}, pass {pass_index}, "
        f"subject {target_subject!r}"
    )


sys.argv = [
    "ontology_corpus_induction_v1_6.py",

    "--experiment-name",
    "exp11_domain_adaptive_v_generic",

    "--provider",
    "google",

    "--model",
    "gemini-3.1-pro-preview",

    "--prompt-condition",
    "domain_adaptive",

    "--discovery-mode",
    "batch",

    "--sample-size",
    "50",

    "--sample-seed",
    "42",

    "--batch-size",
    "10",

    "--claims-to-use",
    "2",

    "--chunks-to-use",
    "2",

    "--max-output-tokens-discovery",
    "5000",

    "--max-output-tokens-curation",
    "7000",

    "--resume-run-dir",
    "/tmp/exp11_gemini_resume_test",
]


try:
    with patch.object(
        pipeline,
        "call_model_json",
        side_effect=unexpected_model_call,
    ), patch.object(
        pipeline,
        "run_relationship_discovery_pass",
        side_effect=intercept_relationship_pass,
    ):
        pipeline.main()

except ExpectedResumePoint as exc:
    print()
    print("=" * 72)
    print("RESUME PATH TEST PASSED")
    print("=" * 72)
    print(str(exc))
    sys.exit(0)

except Exception as exc:
    print()
    print("=" * 72)
    print("RESUME PATH TEST FAILED")
    print("=" * 72)
    print(
        f"{type(exc).__name__}: {exc}"
    )
    raise

else:
    print()
    print("FAIL: pipeline completed without reaching ")
    print("the expected unfinished relationship pass.")
    sys.exit(1)
